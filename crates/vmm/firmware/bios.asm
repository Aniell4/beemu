; beemu firmware — real 16-bit x86 code, executed by the guest.
;
; This replaces a Rust hook that used to inspect `INT n` before the guest's
; IVT saw it. That worked only because the interpreter decodes every
; instruction; hardware does not, so under KVM the guest executed the `INT`
; for real and the hook never ran. Firmware is guest code on a real machine,
; so it is guest code here — one implementation for the interpreter, the JIT
; and KVM alike, with no interception anywhere.
;
; It also means the services talk to the machine the way firmware does: RAM
; size comes from CMOS, disk reads go through the IDE/ATAPI controller's
; ports. The old handler read a private copy of the disk image and never
; touched the emulated controller at all.
;
; Loaded at physical 0xF0000, entered at F000:FFF0 (the reset vector).

BITS 16
ORG 0x0000                      ; F000:0000

%define ROM_SEG      0xF000
%define VGA_TEXT_SEG 0xB800
%define EBDA_SEG     0x9FC0

; --- BIOS data area, segment 0x40 -------------------------------------------
%define BDA_SEG          0x0040
%define BDA_EQUIP        0x10   ; equipment word
%define BDA_MEM_KB       0x13   ; conventional memory, KB
%define BDA_EBDA         0x0E   ; segment of the extended BIOS data area

; Where the firmware keeps what it records about itself: the services it has
; been asked for, the sequence they came in, and which of them it refused.
;
; Not in low memory. Everything from 0x0500 to 0x7BFF belongs to whatever is
; being booted, and a master boot record's first act is to relocate itself to
; **0x0600** and carry on running from there. A firmware keeping its notes at
; 0x0600 therefore writes over the code that is calling it, on every disk
; service that code asks for. What comes out is a crash with no message,
; hundreds of instructions later, inside a boot sector nobody suspects — here
; it left an installed Windows executing at address 0x23.
;
; The extended BIOS data area is the memory a firmware may keep, and this is
; the second thing to move into it after the disk controller's own structures.
%define DBG_SEG          0x9F80
%define BDA_CURSOR       0x50   ; cursor position, page 0
%define BDA_VIDEO_MODE   0x49
%define BDA_VIDEO_COLS   0x4A
%define BDA_KB_FLAGS     0x17   ; shift/toggle state, two bytes
%define BDA_KB_HEAD      0x1A   ; next key to be taken out
%define BDA_KB_TAIL      0x1C   ; where the next key goes in
%define BDA_KB_START     0x80   ; the ring's bounds, which software may move
%define BDA_KB_END       0x82
%define BDA_KB_EXT       0x96   ; bit 1: the byte just read was the E0 prefix
%define BDA_HD_COUNT     0x75   ; how many hard disks the firmware found
%define BDA_CRTC_PORT    0x63
%define BDA_ROWS_LESS_1  0x84
%define BDA_CHAR_HEIGHT  0x85
; The default ring: sixteen two-byte entries at 0x40:001E, ending at 0x40:003E.
%define KB_RING_START    0x1E
%define KB_RING_END      0x3E

; --- ATA/ATAPI, primary channel ---------------------------------------------
%define ATA_DATA     0x1F0
%define ATA_ERROR    0x1F1
%define ATA_FEATURES 0x1F1
%define ATA_SECCNT   0x1F2
%define ATA_LBA0     0x1F3
%define ATA_LBA1     0x1F4
%define ATA_LBA2     0x1F5
%define ATA_DRIVE    0x1F6
%define ATA_STATUS   0x1F7
%define ATA_COMMAND  0x1F7
%define ATA_ALTSTAT  0x3F6

%define ATA_ST_BSY   0x80
%define ATA_ST_DRDY  0x40
%define ATA_ST_DRQ   0x08
%define ATA_ST_ERR   0x01

%define CMD_PACKET       0xA0
%define CMD_IDENTIFY_PKT 0xA1
%define CMD_READ_SECTORS 0x20

; ===========================================================================
; Entry from the reset vector.
; ===========================================================================
init:
    cli
    cld
    xor ax, ax
    mov ss, ax
    mov sp, 0x7000              ; a stack below the boot sector load address
    mov ds, ax
    mov es, ax

    call install_ivt
    call init_bda
    call vga_init
    call init_pic
    call init_pit
    ; Ask the SATA controller whether anything is on it, before anything can
    ; ask us. A loader wants to know what drives exist almost immediately.
    call ahci_probe

    ; And publish the count where software reads it directly.
    ;
    ; The BIOS data area has carried the number of hard disks at 0x40:0x75
    ; since there were hard disks, and plenty of software reads it rather than
    ; calling INT 13h to find out — including the parts of Windows that decide
    ; which disks the firmware can boot from. Leaving it zero describes a
    ; machine with no hard disk at all, which is what Windows' installer says
    ; back: it finds the disk through its own driver, sees the firmware
    ; claiming none, and refuses to install to a disk it believes the machine
    ; cannot boot.
    ;
    ; It has to be set here rather than in `init_bda`, because until the probe
    ; above has run there is nothing to say.
    push ax
    push ds
    mov ax, BDA_SEG
    mov ds, ax
    mov al, [cs:hd_present]
    mov [BDA_HD_COUNT], al
    pop ds
    pop ax

    mov si, msg_banner
    call print_string

    call check_hard_disk

    ; Interrupts on before anything is handed control. A loader that waits at
    ; a prompt does so with `hlt`, which never returns if the timer and the
    ; keyboard cannot reach the CPU.
    sti

    ; Hand control to the boot device.
    int 0x19

.hang:
    hlt
    jmp .hang

; ---------------------------------------------------------------------------
; Point every vector at its handler, then override the ones we implement.
; Unclaimed vectors land on an IRET so a stray INT is harmless rather than a
; jump into whatever happened to be in memory.
; ---------------------------------------------------------------------------
install_ivt:
    push ds
    push es
    xor ax, ax
    mov es, ax                  ; ES = 0, the IVT

    mov cx, 256
    xor di, di
.fill:
    mov word [es:di], int_ignore
    mov word [es:di + 2], ROM_SEG
    add di, 4
    loop .fill

    mov di, 0x10 * 4
    mov word [es:di], int10
    mov word [es:di + 2], ROM_SEG
    mov di, 0x11 * 4
    mov word [es:di], int11
    mov word [es:di + 2], ROM_SEG
    mov di, 0x12 * 4
    mov word [es:di], int12
    mov word [es:di + 2], ROM_SEG
    mov di, 0x13 * 4
    mov word [es:di], int13
    mov word [es:di + 2], ROM_SEG
    mov di, 0x15 * 4
    mov word [es:di], int15
    mov word [es:di + 2], ROM_SEG
    mov di, 0x16 * 4
    mov word [es:di], int16
    mov word [es:di + 2], ROM_SEG
    mov di, 0x18 * 4
    mov word [es:di], int18
    mov word [es:di + 2], ROM_SEG
    mov di, 0x19 * 4
    mov word [es:di], int19
    mov word [es:di + 2], ROM_SEG
    mov di, 0x1A * 4
    mov word [es:di], int1a
    mov word [es:di + 2], ROM_SEG

    ; The hardware interrupts. Every one of these must acknowledge the
    ; controller before returning: an unacknowledged interrupt leaves the PIC
    ; refusing everything below it, which stops the timer as surely as the
    ; line that raised it.
    mov di, 0x08 * 4
    mov word [es:di], irq0_timer
    mov word [es:di + 2], ROM_SEG
    mov di, 0x09 * 4
    mov word [es:di], irq1_keyboard
    mov word [es:di + 2], ROM_SEG
    mov cx, 6                   ; IRQs 2-7
    mov di, 0x0A * 4
.irq_master:
    mov word [es:di], irq_master_ack
    mov word [es:di + 2], ROM_SEG
    add di, 4
    loop .irq_master
    mov cx, 8                   ; IRQs 8-15
    mov di, 0x70 * 4
.irq_slave:
    mov word [es:di], irq_slave_ack
    mov word [es:di + 2], ROM_SEG
    add di, 4
    loop .irq_slave

    ; INT 1Ch is the guest's own hook, invoked by the timer handler. It
    ; defaults to a bare IRET — pointing it at anything that raises INT 1Ch
    ; would recurse until the stack was gone.
    mov di, 0x1C * 4
    mov word [es:di], int_ignore
    mov word [es:di + 2], ROM_SEG
    pop es
    pop ds
    ret

; ---------------------------------------------------------------------------
; IRQ 0 — the timer. Advance the tick the BDA publishes, give the guest its
; hook, then acknowledge.
; ---------------------------------------------------------------------------
irq0_timer:
    push ax
    push ds
    push bx
    mov ax, BDA_SEG
    mov ds, ax
    ; The 32-bit tick count at 0x6C, wrapping once a day at 0x1800B0.
    add word [0x6C], 1
    adc word [0x6E], 0
    cmp word [0x6E], 0x18
    jb .no_wrap
    cmp word [0x6C], 0x00B0
    jb .no_wrap
    mov word [0x6C], 0
    mov word [0x6E], 0
    mov byte [0x70], 1          ; the rollover flag
.no_wrap:
    pop bx
    pop ds
    pop ax
    int 0x1C                    ; the guest's hook, as a real BIOS does
    push ax
    mov al, 0x20
    out 0x20, al                ; end of interrupt
    pop ax
    iret

; ---------------------------------------------------------------------------
; IRQ 1 — the keyboard. Take the byte from the controller and put it in the
; ring buffer the BDA publishes, which is where INT 16h reads from.
; ---------------------------------------------------------------------------
irq1_keyboard:
    push ax
    push bx
    push ds
    mov ax, BDA_SEG
    mov ds, ax

    in al, 0x60

    ; E0 introduces a key the original layout had no code for — the arrows,
    ; the right-hand modifiers — and arrives as its own byte. Remember it and
    ; wait for the one that follows.
    cmp al, 0xE0
    jne .not_prefix
    or byte [BDA_KB_EXT], 0x02
    jmp .done
.not_prefix:
    ; Whether this code followed the prefix, taken and cleared in one place so
    ; that every path below agrees about it.
    mov bl, [BDA_KB_EXT]
    and bl, 0x02
    and byte [BDA_KB_EXT], ~0x02

    ; Shift, control, alt and the locks change state and produce no key.
    call kb_modifier
    jc .done

    test al, 0x80
    jnz .done                   ; the release of anything else is not an event

    call scan_to_ascii          ; AL = ascii, AH = scan code
    ; An extended key has no character of its own: E0 4B is the left arrow,
    ; while 4B alone is the keypad's 4. Handing back the keypad's digit for an
    ; arrow key is worse than handing back nothing.
    or bl, bl
    jz .mapped
    xor al, al
.mapped:
    ; Worth buffering if it has either a character or a scan code software can
    ; act on. Requiring a character loses every arrow and function key, which
    ; between them are most of a boot menu.
    or ax, ax
    jz .done

    mov bx, [BDA_KB_TAIL]
    push bx
    add bx, 2
    cmp bx, [BDA_KB_END]        ; past the end of the buffer?
    jb .no_wrap
    mov bx, [BDA_KB_START]
.no_wrap:
    cmp bx, [BDA_KB_HEAD]       ; would it meet the head? then it is full
    je .full
    mov [BDA_KB_TAIL], bx
    pop bx
    mov [bx], ax                ; ascii in the low byte, scan code above
    jmp .done
.full:
    pop bx
.done:
    mov al, 0x20
    out 0x20, al
    pop ds
    pop bx
    pop ax
    iret

; Acknowledge and return: a line nothing has claimed yet.
irq_master_ack:
    push ax
    mov al, 0x20
    out 0x20, al
    pop ax
    iret

irq_slave_ack:
    push ax
    mov al, 0x20
    out 0xA0, al                ; the slave first, then the master
    out 0x20, al
    pop ax
    iret

; ---------------------------------------------------------------------------
; Put the interrupt controllers where a PC has them: the master's eight lines
; at vectors 0x08-0x0F, the slave's at 0x70-0x77. The processor's own
; exceptions occupy 0x00-0x1F, so the master overlaps them — that collision is
; part of the architecture, and every operating system remaps it later.
; ---------------------------------------------------------------------------
init_pic:
    mov al, 0x11                ; ICW1: begin initialisation, ICW4 to follow
    out 0x20, al
    out 0xA0, al

    mov al, 0x08                ; ICW2: master vector base
    out 0x21, al
    mov al, 0x70                ; ICW2: slave vector base
    out 0xA1, al

    mov al, 0x04                ; ICW3: a slave is attached to line 2
    out 0x21, al
    mov al, 0x02                ; ICW3: this slave is on line 2
    out 0xA1, al

    mov al, 0x01                ; ICW4: 8086 mode
    out 0x21, al
    out 0xA1, al

    ; Unmask the timer, the keyboard and the cascade; leave the rest masked
    ; until something claims them.
    mov al, 0xF8                ; master: lines 0, 1, 2 enabled
    out 0x21, al
    mov al, 0xFF
    out 0xA1, al
    ret

; ---------------------------------------------------------------------------
; Start the interval timer. Channel 0, square wave, with the full 16-bit
; divisor: 1193182 / 65536, the 18.2 Hz a PC has ticked at since 1981, and the
; rate everything that counts BIOS ticks assumes.
;
; Firmware has to do this. An unprogrammed timer never fires, and software
; that waits by halting — which is all of it — waits forever.
; ---------------------------------------------------------------------------
init_pit:
    mov al, 0x36                ; channel 0, both bytes, mode 3, binary
    out 0x43, al
    xor al, al
    out 0x40, al                ; divisor low
    out 0x40, al                ; divisor high, so 0 meaning 65536
    ret

; ---------------------------------------------------------------------------
; The BIOS data area the guest reads directly.
; ---------------------------------------------------------------------------
init_bda:
    push ds
    mov ax, BDA_SEG
    mov ds, ax
    ; 80x25 colour and a coprocessor, and no diskette drive — because there is
    ; no diskette drive. The bit that says there is one is bit zero, and
    ; setting it had software enumerating a floppy this machine does not have
    ; and cannot answer for.
    mov word [BDA_EQUIP], 0x0022
    ; Conventional memory stops four kilobytes short of where it could, and
    ; the extended BIOS data area occupies the rest. Everything the firmware
    ; has to keep across a boot lives there — the disk controller's command
    ; list above all — and this pair of numbers is the only thing that stops
    ; a loader from using the same memory for itself.
    mov word [BDA_MEM_KB], 636
    mov word [BDA_EBDA], EBDA_SEG
    mov word [BDA_CURSOR], 0
    mov byte [BDA_VIDEO_MODE], 3
    mov word [BDA_VIDEO_COLS], 80
    mov word [BDA_CRTC_PORT], 0x3D4 ; colour adapter; mono would be 0x3B4
    mov byte [BDA_ROWS_LESS_1], 24
    mov byte [BDA_CHAR_HEIGHT], 16

    ; The keyboard ring. Head and tail must start inside the buffer, not at
    ; zero: an uninitialised head is offset zero, so the first key IRQ 1 took
    ; was written over the start of this very table and INT 16h handed back
    ; whatever happened to be there. Nothing noticed for a long time because
    ; every guest that had run drove the 8042 itself and never asked the BIOS
    ; for a key. Windows' boot manager does ask, forever, and got a buffer that
    ; never looked empty and never held a key it could use.
    mov word [BDA_KB_HEAD], KB_RING_START
    mov word [BDA_KB_TAIL], KB_RING_START
    mov word [BDA_KB_START], KB_RING_START
    mov word [BDA_KB_END], KB_RING_END
    mov word [BDA_KB_FLAGS], 0
    pop ds
    ret

; ===========================================================================
; INT 10h — video.
; ===========================================================================
int10:
    ; Counted, like the disk service below it: when a guest stops making
    ; progress the only thing that says why is which service it is asking for.
    push ds
    push bx
    mov bx, DBG_SEG
    mov ds, bx
    mov bx, [0x0F8]
    cmp bx, 40
    jae .no_room
    shl bx, 1
    add bx, 0x180
    mov [bx], ax
.no_room:
    inc word [0x0F8]
    mov [0x0FE], ax
    pop bx
    pop ds
    cmp ah, 0x00
    je .set_mode
    cmp ah, 0x0E
    je .teletype
    cmp ah, 0x02
    je .set_cursor
    cmp ah, 0x03
    je .get_cursor
    cmp ah, 0x09
    je .write_char_attr
    cmp ah, 0x13
    je .write_string
    cmp ah, 0x06
    je .scroll
    cmp ah, 0x07
    je .scroll
    cmp ah, 0x0F
    je .get_mode
    cmp ah, 0x4F
    je vbe
    cmp ah, 0x11
    je .font
    iret

; AH=11h — the character generator. Only AL=30h matters: "where is the font".
;
; Anything drawing text onto a graphics mode needs the glyphs, and a BIOS has
; carried them since text modes were the only modes. Windows' boot manager
; asks six times before giving up: it sets a graphics mode, cannot find a
; font, puts the mode back and sits at a blank screen with a cursor on it,
; which is a remarkably quiet way to fail.
.font:
    cmp al, 0x30
    jne .font_done
    push ax
    ; Every request is answered with the one font this ROM carries. A real
    ; adapter has several sizes; software asks for the one it wants and copes
    ; with what it gets, because the size comes back in CX.
    mov ax, ROM_SEG
    mov es, ax
    mov bp, vga_font
    mov cx, 16                  ; bytes per character
    mov dl, 24                  ; rows on screen, less one
    pop ax
.font_done:
    iret

.get_mode:
    push ds
    push bx
    mov bx, BDA_SEG
    mov ds, bx
    mov al, [BDA_VIDEO_MODE]
    mov ah, [BDA_VIDEO_COLS]
    pop bx
    pop ds
    xor bh, bh                  ; page zero
    iret

; Scroll or blank a window — the call that clears the screen, and the one
; whose absence left ISOLINUX drawing over whatever was already there.
;   AH = 6 up, 7 down.  AL = lines, or 0 to blank the whole window.
;   BH = attribute for the blanked lines.
;   CH, CL = top-left row and column.  DH, DL = bottom-right.
.scroll:
    push bp
    mov bp, sp
    sub sp, 16                  ; locals, addressed below
    push es
    push ds
    pusha

    ; Clamp to the screen: callers do ask for row 25.
    cmp dh, 24
    jbe .row_ok
    mov dh, 24
.row_ok:
    cmp dl, 79
    jbe .col_ok
    mov dl, 79
.col_ok:
    cmp ch, dh
    ja .scroll_done
    cmp cl, dl
    ja .scroll_done

    mov [bp - 2], bh            ; attribute
    movzx bx, ch
    mov [bp - 4], bx            ; top row
    movzx bx, cl
    mov [bp - 6], bx            ; left column
    movzx bx, dh
    sub bx, [bp - 4]
    inc bx
    mov [bp - 8], bx            ; rows in the window
    movzx bx, dl
    sub bx, [bp - 6]
    inc bx
    mov [bp - 10], bx           ; columns in the window

    movzx bx, al                ; lines requested
    or bx, bx
    jz .whole
    cmp bx, [bp - 8]
    jb .have_lines
.whole:
    mov bx, [bp - 8]            ; zero, or too many, means the whole window
.have_lines:
    mov [bp - 12], bx

    mov ax, VGA_TEXT_SEG
    mov es, ax
    mov ds, ax

    ; Move the rows that survive, from the top down.
    mov word [bp - 14], 0
.move:
    mov cx, [bp - 8]
    sub cx, [bp - 12]
    cmp [bp - 14], cx
    jae .blank
    mov ax, [bp - 4]
    add ax, [bp - 14]
    call .row_addr
    mov di, ax                  ; destination
    mov ax, [bp - 4]
    add ax, [bp - 14]
    add ax, [bp - 12]
    call .row_addr
    mov si, ax                  ; source, `lines` further down
    mov cx, [bp - 10]
    rep movsw
    inc word [bp - 14]
    jmp .move

    ; Blank the rows that were vacated.
.blank:
    mov word [bp - 14], 0
.blank_row:
    mov cx, [bp - 12]
    cmp [bp - 14], cx
    jae .scroll_done
    mov ax, [bp - 4]
    add ax, [bp - 8]
    sub ax, [bp - 12]
    add ax, [bp - 14]
    call .row_addr
    mov di, ax
    mov cx, [bp - 10]
    mov ah, [bp - 2]
    mov al, ' '
    rep stosw
    inc word [bp - 14]
    jmp .blank_row

.scroll_done:
    popa
    pop ds
    pop es
    mov sp, bp
    pop bp
    iret

; AX = absolute row in, AX = byte offset of its first in-window cell out.
; The window's left column comes from the caller's frame. Local to INT 10h so
; that it does not close the scope the handlers below it are named in.
.row_addr:
    push bx
    push dx
    mov bx, 80
    mul bx                      ; DX:AX = row * 80
    add ax, [bp - 6]
    shl ax, 1                   ; two bytes a cell
    pop dx
    pop bx
    ret

.set_mode:
    push ds
    push ax
    mov ax, BDA_SEG
    mov ds, ax
    pop ax
    mov [BDA_VIDEO_MODE], al
    mov word [BDA_CURSOR], 0
    pop ds
    call vga_clear
    iret

.teletype:
    call putchar
    iret

.set_cursor:
    push ds
    push ax
    mov ax, BDA_SEG
    mov ds, ax
    pop ax
    mov [BDA_CURSOR], dl        ; column
    mov [BDA_CURSOR + 1], dh    ; row
    pop ds
    call vga_move_cursor
    iret

.get_cursor:
    push ds
    mov ax, BDA_SEG
    mov ds, ax
    mov dl, [BDA_CURSOR]
    mov dh, [BDA_CURSOR + 1]
    pop ds
    mov cx, 0x0607              ; a plausible cursor shape
    iret

.write_char_attr:
    ; AL = char, BL = attribute, CX = count.
    push cx
.wca_loop:
    push cx
    call putchar
    pop cx
    loop .wca_loop
    pop cx
    iret

.write_string:
    ; ES:BP = string, CX = length.
    push si
    push ds
    push cx
    push es
    pop ds
    mov si, bp
.ws_loop:
    lodsb
    push cx
    call putchar
    pop cx
    loop .ws_loop
    pop cx
    pop ds
    pop si
    iret

; ===========================================================================
; INT 11h — equipment list. INT 12h — conventional memory size.
; ===========================================================================
int11:
    push ds
    push bx
    mov bx, BDA_SEG
    mov ds, bx
    mov ax, [BDA_EQUIP]
    pop bx
    pop ds
    iret

int12:
    push ds
    push bx
    mov bx, BDA_SEG
    mov ds, bx
    mov ax, [BDA_MEM_KB]
    pop bx
    pop ds
    iret

; ===========================================================================
; INT 15h — miscellaneous system services.
; ===========================================================================
; Return from INT 15h with the carry flag as the result.
;
; IRET restores the caller's flags from the stack, so `clc` or `stc` before it
; changes nothing at all: the caller sees the flags it arrived with. The
; result has to be written into the saved flags themselves. Linux ends its
; memory-map walk when the carry is set, so a stale one stops it after the
; first entry — the machine then has 640 KB and cannot finish booting.
int15_ok:
    push bp
    mov bp, sp
    and word [bp + 6], 0xFFFE
    pop bp
    iret

int15_err:
    push bp
    mov bp, sp
    or word [bp + 6], 0x0001
    pop bp
    iret

int15:
    push ds
    push bx
    mov bx, DBG_SEG
    mov ds, bx
    inc word [0x0FA]
    pop bx
    pop ds
    cmp ax, 0xE820
    je e820
    cmp ah, 0x88
    je .ext_mem
    cmp ah, 0xC0
    je .unsupported
    cmp ah, 0x24
    je .a20
    ; Anything else: report unsupported, as a real BIOS does.
    mov ah, 0x86
    jmp int15_err

.ext_mem:
    ; Legacy: extended memory above 1MB, in KB, in sixteen bits. That
    ; interface cannot express more than 64MB whatever the machine has, so it
    ; reports saturated; anything that needs the real size uses E820.
    mov ax, 0xFC00
    jmp int15_ok

.a20:
    ; A20 gate support: report it enabled, which it is — we never gate it.
    cmp al, 0x03
    jne .a20_done
    mov bx, 0x0003
.a20_done:
    mov ah, 0
    jmp int15_ok

.unsupported:
    mov ah, 0x86
    jmp int15_err

; --- INT 15h AX=E820: the memory map ---------------------------------------
; EBX is the continuation index, ES:DI the 20-byte buffer, EDX 'SMAP'.
e820:
    cmp edx, 0x534D4150
    jne .fail
    cmp ecx, 20
    jb .fail

    ; The map is not reconstructed here. The VMM knows the real layout and
    ; writes it below in the format this call already returns, so the service
    ; is a bounds check and a copy. Deriving it from CMOS instead would mean
    ; packed 64KB units and a ceiling just under 4GB — a limit of that
    ; interface, not of the machine.
    push si
    push cx
    push ax
    push di

    movzx ax, byte [cs:e820_count]
    cmp bx, ax
    jae .end_of_map

    mov ax, bx
    mov cl, 20
    mul cl                      ; AX = index * 20
    add ax, e820_table
    mov si, ax

    mov cx, 20
.copy:
    mov al, [cs:si]
    mov [es:di], al
    inc si
    inc di
    loop .copy

    pop di
    pop ax
    pop cx
    pop si

    mov eax, 0x534D4150
    mov ecx, 20
    inc ebx
    push ax
    movzx ax, byte [cs:e820_count]
    cmp bx, ax
    pop ax
    jb .more
    xor ebx, ebx                ; the last entry reports EBX = 0
.more:
    jmp int15_ok

.end_of_map:
    pop di
    pop ax
    pop cx
    pop si
    xor ebx, ebx
    jmp int15_err
.fail:
    mov ah, 0x86
    jmp int15_err

%define E820_MAX 64

; ===========================================================================
; INT 16h — keyboard, through the controller's own ports.
; ===========================================================================
; ===========================================================================
; INT 1Ah — the system clock.
;
; Small, and its absence is not. A loader that waits for anything measures the
; wait against this: it reads the tick, does its work, reads again, and gives
; up when enough have passed. Left unimplemented the vector lands on a bare
; IRET, the count never changes, and "enough time" never arrives — so a boot
; manager sits in a timing loop for ever, having asked the firmware nothing at
; all and touched no device, which is exactly as invisible as it sounds.
; ===========================================================================
int1a:
    cmp ah, 0x00
    je .get_ticks
    cmp ah, 0x01
    je .set_ticks
    cmp ah, 0x02
    je .get_time
    cmp ah, 0x04
    je .get_date
    stc
    iret

.get_ticks:
    push ds
    push bx
    mov bx, BDA_SEG
    mov ds, bx
    mov dx, [0x6C]              ; the count the timer handler maintains
    mov cx, [0x6E]
    mov al, [0x70]              ; whether it has passed midnight since asked
    mov byte [0x70], 0          ; which is reported once and then cleared
    pop bx
    pop ds
    clc
    iret

.set_ticks:
    push ds
    push bx
    mov bx, BDA_SEG
    mov ds, bx
    mov [0x6C], dx
    mov [0x6E], cx
    mov byte [0x70], 0
    pop bx
    pop ds
    clc
    iret

; The wall clock, from the same CMOS registers a real machine reads. Answered
; in the binary-coded decimal those registers hold, because that is what every
; caller unpacks.
.get_time:
    push ax
    mov al, 0x04                ; hours
    call cmos_read
    mov ch, al
    mov al, 0x02                ; minutes
    call cmos_read
    mov cl, al
    mov al, 0x00                ; seconds
    call cmos_read
    mov dh, al
    pop ax
    mov dl, 0                   ; no daylight saving in force
    mov ah, 0
    clc
    iret

.get_date:
    push ax
    mov al, 0x09                ; year within the century
    call cmos_read
    mov cl, al
    mov al, 0x08                ; month
    call cmos_read
    mov dh, al
    mov al, 0x07                ; day
    call cmos_read
    mov dl, al
    pop ax
    mov ch, 0x20                ; the century, which CMOS does not carry
    mov ah, 0
    clc
    iret

; Read CMOS register AL into AL.
cmos_read:
    push dx
    out 0x70, al
    mov dx, 0x71
    in al, dx
    pop dx
    ret

int16:
    push ds
    push bx
    mov bx, DBG_SEG
    mov ds, bx
    inc word [0x0FC]
    mov [0x16C], ax             ; which service, for when the guest stops here
    pop bx
    pop ds
    cmp ah, 0x00
    je .getkey
    cmp ah, 0x10
    je .getkey
    cmp ah, 0x01
    je .peek
    cmp ah, 0x11
    je .peek
    cmp ah, 0x02
    je .shift_flags
    xor ax, ax
    iret

; Take the next key, waiting for one. Reads the ring buffer IRQ 1 fills.
.getkey:
    push ds
    push bx
    push ax
    mov ax, BDA_SEG
    mov ds, ax
    pop ax
.wait:
    mov bx, [BDA_KB_HEAD]
    cmp bx, [BDA_KB_TAIL]
    jne .have
    ; `INT` cleared IF on the way in, so without this the halt below would
    ; wait for an interrupt that can never be delivered. IRET restores the
    ; caller's flags, so enabling them here is not visible to the caller.
    sti
    hlt
    jmp .wait
.have:
    mov ax, [bx]                ; AL = ascii, AH = scan code
    add bx, 2
    cmp bx, [BDA_KB_END]
    jb .stored
    mov bx, [BDA_KB_START]
.stored:
    mov [BDA_KB_HEAD], bx
    pop bx
    pop ds
    iret

; Is one waiting? ZF clear means yes, and the key stays in the buffer.
.peek:
    push ds
    push bx
    push ax
    mov ax, BDA_SEG
    mov ds, ax
    pop ax
    mov bx, [BDA_KB_HEAD]
    cmp bx, [BDA_KB_TAIL]
    je .empty
    mov ax, [bx]
    pop bx
    pop ds
    ; Return with ZF clear. `or` on a non-zero word does that, and every entry
    ; in the buffer has either a character or a scan code by construction —
    ; IRQ 1 refuses to store one with neither.
    or ax, ax
    ; Dropping the caller's flags drops its interrupt flag with them, and
    ; `INT` cleared ours on the way in — so without this the caller comes
    ; back with interrupts off and nothing ever turns them on again. The
    ; timer stops, the tick count freezes, and a loop that polls for a key
    ; until some ticks have passed polls for ever: "Press any key to boot
    ; from CD or DVD" stayed on screen with the count stuck at ten.
    sti
    retf 2                      ; drop the caller's flags: ZF is the answer
.empty:
    pop bx
    pop ds
    xor ax, ax
    ; ZF set, meaning nothing is waiting.
    cmp ax, ax
    sti                         ; as above: the caller's own flag is gone
    retf 2

; AH=02h — what is being held down. Software that draws a menu asks this to
; decide whether a key was shifted, so answering zero makes every key look
; unmodified however it was actually typed.
.shift_flags:
    push ds
    push bx
    mov bx, BDA_SEG
    mov ds, bx
    mov al, [BDA_KB_FLAGS]
    mov ah, [BDA_KB_FLAGS + 1]
    pop bx
    pop ds
    iret

; Keep the shift, control, alt and lock state the BDA publishes up to date.
; CF set means AL was one of them and there is no key to buffer.
;
; DS is the BDA segment, as it is everywhere IRQ 1 runs.
kb_modifier:
    push ax
    push bx
    mov ah, al                  ; the original, release bit and all
    and al, 0x7F
    xor bl, bl

    cmp al, 0x2A                ; left shift
    jne .n_lshift
    mov bl, 0x02
.n_lshift:
    cmp al, 0x36                ; right shift
    jne .n_rshift
    mov bl, 0x01
.n_rshift:
    cmp al, 0x1D                ; control, either of them
    jne .n_ctrl
    mov bl, 0x04
.n_ctrl:
    cmp al, 0x38                ; alt, either of them
    jne .n_alt
    mov bl, 0x08
.n_alt:
    or bl, bl
    jz .locks

    ; Held keys: the bit follows the key.
    test ah, 0x80
    jnz .release
    or [BDA_KB_FLAGS], bl
    jmp .handled
.release:
    not bl
    and [BDA_KB_FLAGS], bl
    jmp .handled

    ; Locks toggle when pressed and ignore being let go.
.locks:
    cmp al, 0x3A                ; caps lock
    jne .n_caps
    mov bl, 0x40
.n_caps:
    cmp al, 0x45                ; num lock
    jne .n_num
    mov bl, 0x20
.n_num:
    cmp al, 0x46                ; scroll lock
    jne .n_scroll
    mov bl, 0x10
.n_scroll:
    or bl, bl
    jz .not_mine
    test ah, 0x80
    jnz .handled
    xor [BDA_KB_FLAGS], bl

.handled:
    pop bx
    pop ax
    stc
    ret
.not_mine:
    pop bx
    pop ax
    clc
    ret

; AL = scan code in; AL = ASCII, AH = scan code out.
;
; DS is the BDA segment: the shift and lock state decides the answer.
scan_to_ascii:
    push bx
    mov ah, al                  ; keep the scan code
    test al, 0x80               ; a release, not a press
    jnz .none
    movzx bx, al
    cmp bx, scan_table_len
    jae .none
    ; Either shift selects the other table. Caps lock does not, because it
    ; applies to letters alone — it is folded into the character below.
    test byte [BDA_KB_FLAGS], 0x03
    jz .plain
    add bx, scan_shift
    jmp .fetch
.plain:
    add bx, scan_table
.fetch:
    mov al, [cs:bx]

    test byte [BDA_KB_FLAGS], 0x40
    jz .no_caps
    cmp al, 'a'
    jb .upper
    cmp al, 'z'
    ja .no_caps
    sub al, 0x20
    jmp .no_caps
.upper:
    cmp al, 'A'
    jb .no_caps
    cmp al, 'Z'
    ja .no_caps
    add al, 0x20
.no_caps:

    ; Control folds a letter down to its position in the alphabet, which is
    ; how a terminal receives an interrupt or an end of file. Without it a
    ; guest console cannot be interrupted at all.
    test byte [BDA_KB_FLAGS], 0x04
    jz .no_ctrl
    cmp al, 'a'
    jb .ctrl_upper
    cmp al, 'z'
    ja .no_ctrl
    sub al, 0x60
    jmp .no_ctrl
.ctrl_upper:
    cmp al, 'A'
    jb .no_ctrl
    cmp al, 'Z'
    ja .no_ctrl
    sub al, 0x40
.no_ctrl:

    pop bx
    ret
.none:
    xor al, al
    pop bx
    ret

; Set 1 scan codes to ASCII. Zero means the key has no character of its own —
; the modifiers, the function keys and the arrows — and is delivered by scan
; code alone, which is what software reading a menu expects.
;
; The keypad block at 47-53 carries its digits here. The navigation meanings
; of those keys arrive prefixed with E0 and are blanked by the caller, so both
; readings are available and neither is guessed at.
scan_table:
    db 0,    27,  '1', '2', '3', '4', '5', '6'   ; 00-07
    db '7',  '8', '9', '0', '-', '=', 8,   9     ; 08-0F
    db 'q',  'w', 'e', 'r', 't', 'y', 'u', 'i'   ; 10-17
    db 'o',  'p', '[', ']', 13,  0,   'a', 's'   ; 18-1F
    db 'd',  'f', 'g', 'h', 'j', 'k', 'l', ';'   ; 20-27
    db 39,   '`', 0,   92,  'z', 'x', 'c', 'v'   ; 28-2F
    db 'b',  'n', 'm', ',', '.', '/', 0,   '*'   ; 30-37
    db 0,    ' ', 0,   0,   0,   0,   0,   0     ; 38-3F  alt, space, caps, F1-F5
    db 0,    0,   0,   0,   0,   0,   0,   '7'   ; 40-47  F6-F10, num, scroll, KP7
    db '8',  '9', '-', '4', '5', '6', '+', '1'   ; 48-4F
    db '2',  '3', '0', '.', 0,   0,   0,   0     ; 50-57  KP2-KP., F11
    db 0                                         ; 58     F12
scan_table_len equ $ - scan_table

; The same keys with either shift held.
scan_shift:
    db 0,    27,  '!', '@', '#', '$', '%', '^'   ; 00-07
    db '&',  '*', '(', ')', '_', '+', 8,   9     ; 08-0F
    db 'Q',  'W', 'E', 'R', 'T', 'Y', 'U', 'I'   ; 10-17
    db 'O',  'P', '{', '}', 13,  0,   'A', 'S'   ; 18-1F
    db 'D',  'F', 'G', 'H', 'J', 'K', 'L', ':'   ; 20-27
    db '"',  '~', 0,   '|', 'Z', 'X', 'C', 'V'   ; 28-2F
    db 'B',  'N', 'M', '<', '>', '?', 0,   '*'   ; 30-37
    db 0,    ' ', 0,   0,   0,   0,   0,   0     ; 38-3F
    db 0,    0,   0,   0,   0,   0,   0,   '7'   ; 40-47
    db '8',  '9', '-', '4', '5', '6', '+', '1'   ; 48-4F
    db '2',  '3', '0', '.', 0,   0,   0,   0     ; 50-57
    db 0                                         ; 58

; ===========================================================================
; INT 19h — boot: load the first sector of the boot device and jump to it.
; ===========================================================================
int19:
    ; El Torito no-emulation boot: the loader lives at the sector the boot
    ; catalogue named, which the VMM has already resolved for us and left in
    ; the ROM's parameter block. Read it into 0000:7C00 and enter it.
    cmp byte [cs:boot_drive], 0xE0
    jne int18                   ; no disc fitted; the disk is all there is
    mov ax, 0
    mov es, ax
    mov bx, 0x7C00

    mov eax, [cs:boot_lba]
    mov cx, [cs:boot_sectors]
    mov dl, [cs:boot_drive]
    call disk_read

    jc int18

    ; DL is the drive the loader will ask about later.
    mov dl, [cs:boot_drive]
    xor ax, ax
    mov ds, ax
    mov es, ax
    jmp 0x0000:0x7C00

; ---------------------------------------------------------------------------
; INT 18h — the disc's loader gave up; try the next device, which is the disk.
;
; This is how an installed system boots from a machine that still has its
; installation disc in the drive. Windows' disc loader prints "press any key
; to boot from CD" and, when nothing is pressed, comes here — expecting the
; firmware to carry on down its boot order rather than to stop. A firmware
; that stops here reinstalls the operating system every time the machine
; restarts, which is not obviously a firmware fault from the far side.
; ---------------------------------------------------------------------------
int18:
    cmp byte [cs:hd_present], 0
    je .no_boot

    xor ax, ax
    mov es, ax
    mov bx, 0x7C00
    xor eax, eax                ; the master boot record, sector zero
    mov cx, 1
    mov dl, 0x80
    call disk_read
    jc .no_boot

    ; A sector is only a boot sector if it says so. Entering one that does not
    ; is entering whatever happens to be on the disk.
    cmp word [es:0x7DFE], 0xAA55
    jne .no_boot

    mov si, msg_boot_disk
    call print_string
    mov dl, 0x80
    xor ax, ax
    mov ds, ax
    mov es, ax
    jmp 0x0000:0x7C00

.no_boot:
    mov si, msg_noboot
    call print_string
.halt:
    hlt
    jmp .halt

; ===========================================================================
; INT 13h — disk, through the ATAPI controller.
; ===========================================================================
int13:
    ; Record the call, so a guest that is not getting what it wants can be
    ; seen asking. There is no other way to watch this from outside: a
    ; rejected call touches no device, so it leaves no trace anywhere the
    ; machine can see.
    push ds
    push es
    push bx
    push di

    ; The last sixteen extended reads, as a ring: where a guest stopped
    ; reading is what says which file it could not load, and the first calls
    ; logged below are all firmware's own — long finished by then.
    ;
    ; The packet is at the caller's DS:SI, so it is copied out while DS is
    ; still theirs and written through ES, rather than after DS has been
    ; repointed at low memory and the packet reads as whatever is there.
    cmp ah, 0x42
    jne .not_a_read
    push si
    push cx
    mov bx, DBG_SEG
    mov es, bx
    mov di, [es:0x1D8]          ; the ring's next slot
    and di, 0x07
    shl di, 4
    add di, 0x1E0
    ; The whole packet rather than the fields this reads, because a packet
    ; that does not look like one is exactly what needs to be seen.
    mov cx, 8
    cld
    rep movsw
    inc word [es:0x1D8]
    pop cx
    pop si
.not_a_read:

    mov bx, DBG_SEG
    mov ds, bx

    ; How often each function has been asked for, one byte each, in the
    ; region the memory map withholds — low memory is the guest's to scribble
    ; on, and a loader does scribble on it.
    push es
    push bx
    mov bx, 0xEF00
    mov es, bx
    movzx bx, ah
    shl bx, 1                   ; a word each: a byte wraps after 256 reads
    inc word [es:bx]
    pop bx
    pop es

    mov [0x0F0], ax             ; the function asked for
    mov [0x0F2], dx             ; and the drive it was asked of
    ; The first several calls, in order — but not the disc's, which arrive in
    ; their thousands and would fill this before a loader ever asked about a
    ; disk. The last call alone says what a guest ended up doing and not how
    ; it got there, and the sequence is the part that shows which answer sent
    ; it wrong.
    cmp dl, 0xE0
    je .not_recorded
    mov bx, [0x0F4]
    cmp bx, 24
    jae .no_room
    shl bx, 2
    add bx, 0x100
    mov [bx], ax
    mov [bx + 2], dx
.no_room:
    inc word [0x0F4]            ; how many times
.not_recorded:
    mov bl, [cs:hd_present]
    mov [0x0F6], bl             ; and whether a hard disk was found at all
    pop di
    pop bx
    pop es
    pop ds

    ; One drive exists, and it is the one the machine booted from. Answering
    ; for every number a caller tries is not harmless: a loader probes
    ; downwards to find its own device, and a BIOS that says yes to all of
    ; them sends it round that loop for ever.
    cmp ah, 0x00                ; reset is accepted for any drive
    je .reset
    ; Two drives may exist: the one this booted from, and a hard disk if one
    ; is fitted. Everything else is refused — a loader probes downwards to
    ; find its own device, and a BIOS that says yes to all of them sends it
    ; round that loop for ever.
    push ax
    mov al, [cs:boot_drive]
    cmp dl, al
    pop ax
    je .known_drive
    cmp dl, 0x80
    jne .no_such_drive
    cmp byte [cs:hd_present], 0
    je .no_such_drive
.known_drive:

    cmp ah, 0x00
    je .reset
    cmp ah, 0x41
    je .ext_check
    cmp ah, 0x42
    je .ext_read
    cmp ah, 0x4B
    je .el_torito
    cmp ah, 0x08
    je .params
    cmp ah, 0x48
    je .ext_params
    cmp ah, 0x01
    je .last_status
    cmp ah, 0x02
    je .chs_read
    cmp ah, 0x43
    je .ext_write
    cmp ah, 0x03
    je .chs_write
    cmp ah, 0x15
    je .disk_type
    stc
    mov ah, 0x01
    jmp int13_ret

; AH=01h — how the last operation went.
;
; Every read here either works or is refused on the spot, so the answer is
; always "no error". Refusing the question instead is its own error: a driver
; asks this after a failure to find out what went wrong, and a refusal is a
; second failure on top of the first, about which it can also learn nothing.
.last_status:
    mov ah, 0
    clc
    jmp int13_ret

; AH=15h — what kind of drive this is. Three means a fixed disk and the
; sector count comes back in CX:DX; one would be a diskette. An installer
; walks the drive numbers with this before it asks anything else, and a drive
; that will not answer is one it stops considering.
.disk_type:
    cmp dl, 0x80
    jne .type_optical
    push ds
    push bx
    xor bx, bx
    mov ds, bx
    mov cx, [cs:hd_sectors + 2]
    mov dx, [cs:hd_sectors]
    pop bx
    pop ds
    mov ah, 3                   ; a fixed disk
    clc
    jmp int13_ret
.type_optical:
    mov ah, 2                   ; a diskette-like removable, which a CD is
    clc
    jmp int13_ret

; AH=48h — the drive's parameters, without the twenty-four-bit ceiling that
; AH=08h's cylinder/head/sector answer has.
;
; DS:SI holds a buffer whose first word is how much room it has. Anything from
; twenty-six bytes upwards is a valid request and the answer is truncated to
; fit; the fields past that describe how the drive is attached, which is not
; something this machine can say honestly, so the pointer to them is the
; "no such information" value rather than an invention.
.ext_params:
    push si
    push eax
    push ebx
    push ecx
    push edx

    ; How much room the caller has, taken *before* anything is written back
    ; over it. Writing the answer's size in first and then testing that is
    ; testing our own answer: the optional fields at the end get written
    ; whatever the caller asked for, four bytes past a buffer that stops at
    ; twenty-six — into whatever the caller keeps there.
    mov bx, [si]
    cmp bx, 0x1A
    jb .ext_params_bad

    ; A disc is described as a disc: removable, with a media-change line, in
    ; two-kilobyte blocks and with no meaningful cylinder geometry. Answering
    ; for it with the hard disk's numbers describes a forty-gigabyte fixed
    ; disk where the drive the machine booted from ought to be, and an
    ; operating system trying to place its own boot device finds nothing that
    ; matches it.
    cmp dl, 0x80
    je .ext_params_disk

    mov word [si + 2], 0x0014   ; removable, with a change line
    mov dword [si + 4], 0       ; no cylinders worth reporting
    mov dword [si + 8], 0
    mov dword [si + 12], 0
    mov eax, [cs:cd_blocks]
    mov [si + 16], eax
    mov eax, [cs:cd_blocks + 4]
    mov [si + 20], eax
    mov word [si + 24], 2048    ; bytes per block
    jmp .ext_params_size

.ext_params_disk:
    ; Nothing removable, no media-change line; the geometry below is real.
    mov word [si + 2], 0x0002

    ; Cylinders, from the size — the heads and sectors are the conventional
    ; maxima, and the cylinder count is whatever is left over. Reporting a
    ; geometry that does not multiply out to the disk's size while claiming it
    ; is valid gives a caller two contradictory answers about one disk.
    mov eax, [cs:hd_sectors]
    xor edx, edx
    mov ebx, 255 * 63
    div ebx
    mov [si + 4], eax           ; cylinders
    mov dword [si + 8], 255     ; heads
    mov dword [si + 12], 63     ; sectors per track

    ; The part that decides everything: how many sectors there really are.
    mov eax, [cs:hd_sectors]
    mov [si + 16], eax
    mov eax, [cs:hd_sectors + 4]
    mov [si + 20], eax
    mov word [si + 24], 512     ; bytes per sector

.ext_params_size:
    mov bx, [si]                ; the caller's size again, still untouched
    mov word [si], 0x1A         ; what was filled in
    cmp bx, 0x1E
    jb .ext_params_ok

    ; A pointer to the enhanced disk-drive parameter table. There is none, and
    ; the way to say so is the all-ones pointer — a null one means "there is a
    ; table at zero", which is read and believed.
    mov word [si], 0x1E
    mov word [si + 26], 0xFFFF
    mov word [si + 28], 0xFFFF

    cmp bx, 0x42
    jb .ext_params_ok

    ; The device path: what this drive is attached to, and where.
    ;
    ; Without it a drive has parameters but no place. An operating system
    ; matches the device it booted from against the drives the firmware
    ; described, and the match is made on this — the bus, the interface and
    ; the address on it. Windows resolves its boot device to an optical drive,
    ; finds nothing described as one, and reports no boot device at all: every
    ; disk is then "not the computer's boot disk" and none can be installed to.
    mov word [si], 0x42
    mov word [si + 0x1E], 0xBEDD    ; the key that says this half is filled in
    mov byte [si + 0x20], 0x24      ; and how long it is
    mov byte [si + 0x21], 0
    mov word [si + 0x22], 0

    mov dword [si + 0x24], 'PCI '   ; the bus the controller is on

    cmp dl, 0x80
    je .ext_path_disk
    ; The disc, on the IDE controller at 00:01.0, first channel, master.
    mov dword [si + 0x28], 'ATAP'
    mov dword [si + 0x2C], 'I   '
    mov byte [si + 0x30], 0         ; bus
    mov byte [si + 0x31], 1         ; device
    mov byte [si + 0x32], 0         ; function
    mov byte [si + 0x33], 0         ; channel
    jmp .ext_path_common
.ext_path_disk:
    ; The hard disk, on the SATA controller at 00:05.0, first port.
    mov dword [si + 0x28], 'SATA'
    mov dword [si + 0x2C], '    '
    mov byte [si + 0x30], 0
    mov byte [si + 0x31], 5
    mov byte [si + 0x32], 0
    mov byte [si + 0x33], 0
.ext_path_common:
    mov dword [si + 0x34], 0
    mov dword [si + 0x38], 0        ; master, first unit
    mov dword [si + 0x3C], 0
    mov byte [si + 0x40], 0

    ; The checksum takes this half to zero, and is checked.
    push cx
    push di
    xor al, al
    mov di, si
    add di, 0x1E
    mov cx, 0x23
.ext_path_sum:
    add al, [di]
    inc di
    loop .ext_path_sum
    neg al
    mov [si + 0x41], al
    pop di
    pop cx

.ext_params_ok:
    pop edx
    pop ecx
    pop ebx
    pop eax
    pop si
    clc
    mov ah, 0
    jmp int13_ret

.ext_params_bad:
    pop edx
    pop ecx
    pop ebx
    pop eax
    pop si
    stc
    mov ah, 0x01
    jmp int13_ret

; AH=4Bh — the El Torito specification packet, and the reason a CD loader can
; tell which drive it booted from. Sub-function 0 fills thirteen bytes at
; ES:DI describing the emulation in force, the catalogue and the image.
.el_torito:
    or al, al
    jnz .et_ok                  ; 1 and 2 are catalogue/terminate: nothing to do
    push di
    push eax
    ; The layout is fixed by the specification and every field matters. The
    ; one that matters most is the drive number at offset two: a CD loader
    ; reads it and then calls INT 13h with it, so anything else there sends
    ; every subsequent read to a drive that does not exist. Windows' loader
    ; does exactly that, and a wrong byte here left it retrying a drive it
    ; had invented, for ever, without ever touching the disc.
    mov byte [es:di + 0x00], 0x13       ; packet size, nineteen bytes
    mov byte [es:di + 0x01], 0          ; media type: no emulation
    mov al, [cs:boot_drive]
    mov [es:di + 0x02], al              ; the drive this booted from
    mov byte [es:di + 0x03], 0          ; controller number
    mov eax, [cs:boot_lba]
    mov [es:di + 0x04], eax             ; where the image starts, as a dword
    mov word [es:di + 0x08], 0          ; device specification: master
    mov word [es:di + 0x0A], 0          ; cached buffer segment: none
    mov word [es:di + 0x0C], 0x07C0     ; where it was loaded
    mov ax, [cs:boot_virt_sec]
    mov [es:di + 0x0E], ax              ; length, in 512-byte virtual sectors
    mov byte [es:di + 0x10], 0          ; cylinders, low
    mov byte [es:di + 0x11], 0          ; sectors, and the cylinders' top bits
    mov byte [es:di + 0x12], 0          ; heads
    pop eax
    pop di
.et_ok:
    clc
    mov ah, 0
    jmp int13_ret

.reset:
    call atapi_reset
    clc
    mov ah, 0
    jmp int13_ret

.ext_check:
    ; Extensions present: version 2.1, with device lock, LBA and packet
    ; access. These are the values the loader was given before.
    cmp bx, 0x55AA
    jne .bad
    mov bx, 0xAA55
    mov ah, 0x21
    mov cx, 0x0007
    clc
    jmp int13_ret

.params:
    ; 1024 cylinders, 255 heads, 63 sectors — the largest geometry this call
    ; can express, and the one AH=48h repeats. The loader addresses by LBA;
    ; what matters is that the two answers do not contradict each other.
    mov ch, 0xFF                ; low eight bits of the maximum cylinder
    mov cl, 0xFF                ; sectors 1-63, and the cylinder's top bits
    mov dh, 0xFE                ; maximum head, so 255 of them
    ; How many drives of this kind the machine has. A caller asking about the
    ; hard disk is told about hard disks, and one asking about the boot CD is
    ; told about that — answering with the same number for both leaves an
    ; installer enumerating a drive that is not there.
    mov dl, 0
    cmp byte [cs:hd_present], 0
    je .params_done
    mov dl, 1
.params_done:
    clc
    mov ah, 0
    jmp int13_ret

.ext_read:
    ; DS:SI is the disk address packet:
    ;   +2 sector count, +4 buffer offset, +6 buffer segment, +8 LBA (64-bit)
    push es
    push bx
    push cx
    push eax

    mov cx, [si + 2]
    mov bx, [si + 6]
    mov es, bx
    mov bx, [si + 4]
    mov eax, [si + 8]
    call disk_read
    jc .ext_read_done
    cmp dl, 0x80
    jne .ext_read_done
    call record_sector_sum
.ext_read_done:

    pop eax
    pop cx
    pop bx
    pop es
    jc .read_fail
    clc
    mov ah, 0
    jmp int13_ret

; AH=43h — the same as AH=42h, the other way about.
;
; Windows' loader reaches this on every boot. It reads a disk with no valid
; partition table, decides it needs something to identify the disk by, and
; writes one — a signature into the master boot record. Refusing the write
; leaves the disk nameless: the kernel builds no ARC name for it, nothing can
; answer "which disk did this machine boot from", and Windows' installer
; blocks every drive on the machine, saying the disk's controller may not be
; enabled in the BIOS menu. It is; the firmware simply could not write.
.ext_write:
    push es
    push bx
    push cx
    push eax

    mov cx, [si + 2]
    mov bx, [si + 6]
    mov es, bx
    mov bx, [si + 4]
    mov eax, [si + 8]
    call disk_write

    pop eax
    pop cx
    pop bx
    pop es
    jc .write_fail
    clc
    mov ah, 0
    jmp int13_ret

; AH=03h — the same as AH=02h, the other way about.
.chs_write:
    cmp dl, 0x80
    jne .write_refused
    push es
    pushad
    movzx ebp, al
    call chs_to_lba
    mov cx, bp                  ; ES:BX still point at the caller's buffer
    call disk_write
    jc .chs_write_fail
    popad
    pop es
    clc
    mov ah, 0
    jmp int13_ret
.chs_write_fail:
    popad
    pop es
.write_fail:
    stc
    mov ah, 0x04
    jmp int13_ret
.write_refused:
    stc
    mov ah, 0x03                ; write protected, which a disc is
    jmp int13_ret

.chs_read:
    ; A hard disk must answer these. A loader reads the master boot record by
    ; cylinder zero, head zero, sector one — the oldest call there is — and a
    ; disk that refuses it may as well not be fitted. Windows' CD loader asks
    ; exactly this of drive 0x80 and stops dead when told no.
    cmp dl, 0x80
    je .chs_hard_disk
    ; Optical media genuinely has no geometry, so there it is still refused
    ; rather than guessed at, which is what a real ATAPI BIOS does too.
    stc
    mov ah, 0x01
    jmp int13_ret

.chs_hard_disk:
    push es
    pushad

    movzx ebp, al               ; how many sectors, before anything moves
    call chs_to_lba
    mov cx, bp                  ; ES:BX still point at the caller's buffer
    call disk_read
    jc .chs_hd_fail
    call record_sector_sum
    popad
    pop es
    clc
    mov ah, 0
    jmp int13_ret
.chs_hd_fail:
    popad
    pop es
    stc
    mov ah, 0x04
    jmp int13_ret

.read_fail:
    stc
    mov ah, 0x04                ; sector not found
    jmp int13_ret

.no_such_drive:
    stc
    mov ah, 0x01                ; invalid function or parameter
    jmp int13_ret
.bad:
    stc
    mov ah, 0x01

int13_ret:
    ; How many calls were refused. A guest that stops making progress after a
    ; failed read looks exactly like one that stopped for its own reasons, and
    ; this is the only thing that separates them.
    jnc .no_fault
    push ds
    push es
    push bx
    push ax
    mov bx, DBG_SEG
    mov ds, bx
    inc word [0x1DC]
    mov [0x1DE], ax             ; and what the last one was
    ; Which service was refused, counted separately from how often each was
    ; asked for. A call answered wrongly and a call refused outright look the
    ; same from the far side — the guest stops making progress either way —
    ; and only this says which of the two happened.
    mov bx, 0xEF00
    mov es, bx
    mov bl, [0x0F0 + 1]         ; the function as it was asked for
    xor bh, bh
    shl bx, 1
    add bx, 0x200
    inc word [es:bx]
    pop ax
    pop bx
    pop es
    pop ds
.no_fault:
    ; Return with the caller's flags replaced by ours: the carry we set here
    ; is the result, and an IRET would restore the flags the caller pushed.
    push bp
    mov bp, sp
    ; After the push: [bp] = saved BP, [bp+2] = IP, [bp+4] = CS,
    ; [bp+6] = the caller's FLAGS, which IRET will restore. The result of a
    ; disk call is its carry flag, so it has to be written *there* — an IRET
    ; would otherwise put back the flags the caller arrived with and every
    ; failure would read as success. Addressing [bp+8] instead wrote past the
    ; frame into the caller's own stack, and reported every drive as present:
    ; a loader probing for its own device then never stopped.
    jc .set_cf
    and word [bp + 6], 0xFFFE
    jmp .done
.set_cf:
    or word [bp + 6], 0x0001
.done:
    pop bp
    iret

; ===========================================================================
; ATAPI, programmed I/O.
; ===========================================================================
atapi_reset:
    push ax
    push dx
    mov dx, ATA_ALTSTAT
    mov al, 0x04                ; SRST
    out dx, al
    mov al, 0x00
    out dx, al
    call ata_wait_ready
    pop dx
    pop ax
    ret

; Wait for BSY to clear. Returns with carry set if it never does.
; ===========================================================================
; VBE — the graphics service.
;
; This is how anything that is not Linux gets a framebuffer. Linux has an
; in-tree driver for the display adapter and never asks; Windows' boot manager
; asks for this and nothing else, and when it is missing it falls back to text,
; finds no font it likes, and sits polling the keyboard for ever.
;
; The adapter's own registers do the work — see the DISPI ports below. What
; this adds is the interface every operating system already knows how to call:
; the guest asks in VESA's terms and the firmware translates. Keeping the two
; apart is the point, because the guest must never need to know what is behind
; it.
; ===========================================================================

; The card's register block: the I/O window its second address register
; declares, index register at the base and data register two ports on. Known
; here and nowhere else, as a card's own video BIOS knows its card.
%define DISPI_INDEX 0xC400
%define DISPI_DATA  0xC402
%define LFB_BASE    0xFD000000

; Each entry: mode number, width, height, bits. Terminated by 0xFFFF.
; These numbers are VESA's, and software looks for them by value.
align 2
vbe_modes:
    dw 0x0111, 640,  480,  16
    dw 0x0114, 800,  600,  16
    dw 0x0117, 1024, 768,  16
    dw 0x011A, 1280, 1024, 16
    dw 0x0142, 640,  480,  32
    dw 0x0145, 800,  600,  32
    dw 0x0148, 1024, 768,  32
    dw 0x014B, 1280, 1024, 32
    dw 0xFFFF
VBE_ENTRY equ 8

; The list of numbers alone, which the information block points at.
align 2
vbe_mode_list:
    dw 0x0111, 0x0114, 0x0117, 0x011A
    dw 0x0142, 0x0145, 0x0148, 0x014B
    dw 0xFFFF

; Who the video BIOS says it is: the card the adapter answers as on the bus.
; These said "beemu", and they are what a guest's display settings and any
; hardware inventory print as the adapter's name.
vbe_oem:     db "Tseng Labs ET6000", 0
vbe_vendor:  db "Tseng Labs, Inc.", 0
vbe_product: db "ET6000", 0
vbe_rev:     db "8.00", 0

; The mode currently set, answered by 4F03.
vbe_current: dw 0

; ---------------------------------------------------------------------------
; Find a mode. CX = number (already masked). Returns SI at its entry, carry
; clear; carry set if this adapter has no such mode.
; ---------------------------------------------------------------------------
vbe_find:
    push ax
    mov si, vbe_modes
.next:
    mov ax, [cs:si]
    cmp ax, 0xFFFF
    je .missing
    cmp ax, cx
    je .found
    add si, VBE_ENTRY
    jmp .next
.found:
    pop ax
    clc
    ret
.missing:
    pop ax
    stc
    ret

; ---------------------------------------------------------------------------
; Write AX to DISPI register DX.
; ---------------------------------------------------------------------------
dispi_write:
    push dx
    push ax
    mov ax, dx
    mov dx, DISPI_INDEX
    out dx, ax
    pop ax
    mov dx, DISPI_DATA
    out dx, ax
    pop dx
    ret

; ---------------------------------------------------------------------------
; AH=4Fh — the VBE entry point. AL selects the call.
; ---------------------------------------------------------------------------
vbe:
    cmp al, 0x00
    je vbe_info
    cmp al, 0x01
    je vbe_mode_info
    cmp al, 0x02
    je vbe_set_mode
    cmp al, 0x03
    je vbe_get_mode
    ; Anything else is refused in VESA's own terms: AL says the call was
    ; understood, AH says it did not work.
    mov ax, 0x014F
    iret

; --- 4F00: what this adapter is -------------------------------------------
vbe_info:
    push es
    push di
    pusha
    mov word [es:di + 0], 'VE'
    mov word [es:di + 2], 'SA'
    mov word [es:di + 4], 0x0200        ; VBE 2.0
    mov word [es:di + 6], vbe_oem
    mov word [es:di + 8], ROM_SEG
    mov dword [es:di + 10], 1           ; capabilities: an eight-bit DAC
    mov word [es:di + 14], vbe_mode_list
    mov word [es:di + 16], ROM_SEG
    ; Video memory, in sixty-four kilobyte blocks, asked of the adapter
    ; rather than written down twice.
    mov ax, 10                          ; DISPI: video memory
    mov dx, DISPI_INDEX
    out dx, ax
    mov dx, DISPI_DATA
    in ax, dx
    mov [es:di + 18], ax
    mov word [es:di + 20], 0x0100       ; OEM software revision
    mov word [es:di + 22], vbe_vendor
    mov word [es:di + 24], ROM_SEG
    mov word [es:di + 26], vbe_product
    mov word [es:di + 28], ROM_SEG
    mov word [es:di + 30], vbe_rev
    mov word [es:di + 32], ROM_SEG
    popa
    pop di
    pop es
    mov ax, 0x004F
    iret

; --- 4F01: what one mode is ------------------------------------------------
vbe_mode_info:
    push es
    push di
    pusha
    and cx, 0x1FF                       ; the flags above are not part of it
    call vbe_find
    jc .bad

    ; Clear the block first: software reads fields this does not fill, and
    ; whatever was in its buffer would be read as a real answer.
    push di
    push cx
    mov cx, 256
    xor al, al
    rep stosb
    pop cx
    pop di

    ; Supported, colour, graphics, not VGA-compatible, and reachable as one
    ; flat span. That last bit is what lets a guest map it and draw.
    mov word [es:di + 0], 0x00BB
    mov byte [es:di + 2], 0x07
    mov word [es:di + 4], 64            ; granularity, in KB
    mov word [es:di + 6], 64            ; window size
    mov word [es:di + 8], 0xA000

    mov ax, [cs:si + 2]                 ; width
    mov [es:di + 18], ax
    mov bx, [cs:si + 6]                 ; bits per pixel
    mov [es:di + 25], bl
    ; Bytes per line: width times the bytes a pixel takes.
    push dx
    mov dx, bx
    add dx, 7
    shr dx, 3                           ; bits to bytes, rounded up
    mul dx
    pop dx
    mov [es:di + 16], ax
    mov [es:di + 50], ax                ; and again, for the linear mode

    mov ax, [cs:si + 4]                 ; height
    mov [es:di + 20], ax

    mov byte [es:di + 22], 8            ; character cell, which text uses
    mov byte [es:di + 23], 16
    mov byte [es:di + 24], 1            ; one plane: this is not planar
    mov byte [es:di + 26], 1            ; one bank
    mov byte [es:di + 27], 6            ; direct colour
    mov byte [es:di + 29], 0            ; one page

    ; Where the colours sit in a pixel. Getting these wrong does not stop a
    ; guest drawing — it draws in the wrong colours, which is harder to
    ; notice and harder to explain.
    cmp bl, 32
    je .direct32
    ; Five-six-five.
    mov byte [es:di + 31], 5
    mov byte [es:di + 32], 11
    mov byte [es:di + 33], 6
    mov byte [es:di + 34], 5
    mov byte [es:di + 35], 5
    mov byte [es:di + 36], 0
    jmp .base
.direct32:
    mov byte [es:di + 31], 8
    mov byte [es:di + 32], 16
    mov byte [es:di + 33], 8
    mov byte [es:di + 34], 8
    mov byte [es:di + 35], 8
    mov byte [es:di + 36], 0
    mov byte [es:di + 37], 8
    mov byte [es:di + 38], 24
.base:
    mov dword [es:di + 40], LFB_BASE
    popa
    pop di
    pop es
    mov ax, 0x004F
    iret
.bad:
    popa
    pop di
    pop es
    mov ax, 0x014F
    iret

; --- 4F02: set a mode ------------------------------------------------------
vbe_set_mode:
    pusha
    ; Which mode was asked for, and how it went. A guest that sets a mode and
    ; then puts it back looks identical from outside to one whose request was
    ; refused, and the two want very different fixes.
    push ds
    push ax
    mov ax, DBG_SEG
    mov ds, ax
    mov [0x168], bx
    ; Every mode asked for, in order. Which one came last decides what is on
    ; screen, and a guest that sets graphics, draws, and then asks for text
    ; is telling you something quite different from one whose request failed.
    push bx
    mov bx, [0x16A]
    cmp bx, 6
    jae .no_room
    shl bx, 1
    add bx, 0x170
    pop ax
    push ax
    mov [bx], ax
.no_room:
    pop bx
    inc word [0x16A]
    pop ax
    pop ds
    ; Bit 14 asks for the flat framebuffer and bit 15 to keep what is on
    ; screen; the mode itself is the low nine bits.
    mov cx, bx
    and cx, 0x1FF

    ; Mode 3 is text, and going back to it is how a guest undoes all this.
    cmp cx, 0x03
    je .text

    call vbe_find
    jc .bad

    ; Off first: the adapter latches the shape when it is switched on, so
    ; changing the numbers underneath a running mode is not defined.
    push bx
    mov dx, 4                           ; enable
    xor ax, ax
    call dispi_write
    mov dx, 1                           ; width
    mov ax, [cs:si + 2]
    call dispi_write
    mov dx, 2                           ; height
    mov ax, [cs:si + 4]
    call dispi_write
    mov dx, 3                           ; depth
    mov ax, [cs:si + 6]
    call dispi_write
    mov dx, 4
    pop bx
    mov ax, 0x41                        ; enabled, flat
    test bx, 0x8000
    jz .clearing
    or ax, 0x80                         ; ...and leave memory alone
.clearing:
    call dispi_write

    mov [cs:vbe_current], bx
    popa
    mov ax, 0x004F
    iret

.text:
    mov dx, 4
    xor ax, ax
    call dispi_write                    ; back to what the CRTC says
    mov word [cs:vbe_current], 3
    popa
    mov ax, 0x004F
    iret
.bad:
    popa
    mov ax, 0x014F
    iret

; --- 4F03: which mode is set ----------------------------------------------
vbe_get_mode:
    mov bx, [cs:vbe_current]
    mov ax, 0x004F
    iret

; ===========================================================================
; The SATA controller.
;
; A machine of this decade has one, and an operating system installed on it
; has to be bootable — which means the firmware, not just the guest's driver,
; has to be able to read it. Windows also wants a hard disk to exist before it
; will go on: its CD loader asks for drive 0x80's parameters and stops dead
; when told there is none.
;
; The awkward part is that the controller's registers are memory-mapped above
; the first megabyte, where real mode cannot reach. So the firmware borrows a
; four-gigabyte segment — see `unreal_init` — and addresses them through FS.
; ===========================================================================

%define AHCI_ABAR   0xFE900000
%define AHCI_PORT0  (AHCI_ABAR + 0x100)
; Where the controller's structures live: in the extended BIOS data area,
; which is the only low memory a firmware may keep for itself.
;
; They used to sit at 0x1000, on the grounds that the firmware owned it. It
; does not. A machine that reports 640 KB of conventional memory and no EBDA
; has told every loader that all of it is free, and Windows' takes it at its
; word — bootmgr and winload live down there. Every INT 13h read of the hard
; disk then wrote a command list over the loader's own code, and the card
; wrote its received FIS on top as well. The loader carried on with corrupted
; memory, recorded a disk it could not identify, and Windows' installer
; refused every disk on the machine because it could not tell which one it
; had booted from.
;
; The command list must be a kilobyte aligned and the received-FIS area two
; hundred and fifty-six bytes aligned; both are, here.
%define EBDA_SEG    0x9F00
%define AHCI_CLB    0x9F000
%define AHCI_FIS    0x9F400
%define AHCI_CT     0x9F500

; ---------------------------------------------------------------------------
; Borrow a segment with a four-gigabyte limit and keep it after returning to
; real mode — "unreal" mode, which is how a BIOS has reached memory-mapped
; registers since there were any.
;
; FS is used and nothing else may reload it: a segment register keeps its
; cached descriptor until the selector is written, and writing it in real mode
; puts the limit back to sixty-four kilobytes.
; ---------------------------------------------------------------------------
unreal_init:
    push eax
    push bx
    pushf
    cli

    ; The table is in the ROM, so its linear address is where the ROM is.
    xor eax, eax
    mov ax, cs
    shl eax, 4
    add eax, gdt
    mov [cs:gdt_ptr + 2], eax
    lgdt [cs:gdt_ptr]

    mov eax, cr0
    or eax, 1
    mov cr0, eax
    jmp short .into_pm           ; flush what was decoded as real mode
.into_pm:
    mov bx, 0x08                 ; the four-gigabyte data descriptor
    mov fs, bx
    mov eax, cr0
    and eax, 0xFFFFFFFE
    mov cr0, eax
    jmp short .back
.back:
    popf
    pop bx
    pop eax
    ret

align 8
gdt:
    dq 0                         ; the null descriptor
    ; Base zero, limit four gigabytes, data, writable, 32-bit, page granular.
    dw 0xFFFF, 0x0000
    db 0x00, 0x92, 0xCF, 0x00
gdt_end:
gdt_ptr:
    dw gdt_end - gdt - 1
    dd 0                         ; filled in above, once the ROM knows where it is

; ---------------------------------------------------------------------------
; Is there a disk on the SATA controller? Sets `hd_present`.
;
; Asked once, at start-up, because everything below assumes the answer and a
; port with nothing on it must not be presented to a loader as a drive.
; ---------------------------------------------------------------------------
ahci_probe:
    pushad
    call unreal_init
    ; The port's status register: device present and communication
    ; established is a three in the low four bits.
    mov eax, AHCI_PORT0 + 0x28
    mov eax, [fs:eax]
    and eax, 0x0F
    cmp eax, 3
    jne .none

    ; Point the controller at the structures below and start it.
    mov eax, AHCI_PORT0 + 0x00
    mov dword [fs:eax], AHCI_CLB
    mov eax, AHCI_PORT0 + 0x04
    mov dword [fs:eax], 0
    mov eax, AHCI_PORT0 + 0x08
    mov dword [fs:eax], AHCI_FIS
    mov eax, AHCI_PORT0 + 0x0C
    mov dword [fs:eax], 0
    ; Receive FISes, and run the command list.
    mov eax, AHCI_PORT0 + 0x18
    mov dword [fs:eax], 0x11

    mov byte [cs:hd_present], 1
    popad
    ret
.none:
    mov byte [cs:hd_present], 0
    popad
    ret

; ---------------------------------------------------------------------------
; Read CX sectors from LBA EAX into ES:BX over SATA. Carry set on failure.
;
; One command in slot zero, with a single scatter-gather entry pointing at the
; caller's buffer. That is all a firmware ever needs: it reads a boot sector
; and then a loader, and by the time anything wants depth the operating
; system has its own driver.
; ---------------------------------------------------------------------------
ahci_read:
    mov byte [cs:ahci_writing], 0
    jmp ahci_rw

; The same, the other way about. A firmware that cannot write is not merely
; less useful than one that can: Windows' loader finds a disk with no valid
; partition table, writes a signature to it so that it has something to
; identify the disk by, and carries on. Refuse the write and the disk stays
; unidentifiable — the kernel then builds no ARC name for it, nothing can say
; which disk the machine booted from, and the installer blocks every drive on
; the machine with a message about the BIOS menu.
ahci_write:
    mov byte [cs:ahci_writing], 1
    ; fall through

ahci_rw:
    pushad
    ; The four-gigabyte FS is borrowed again on every call, and what the
    ; caller had is put back afterwards. Setting it up once at start-up only
    ; lasts until something reloads FS, and a loader does: Windows' boot
    ; manager goes into protected mode and back between its disk reads and
    ; comes back with an ordinary sixty-four kilobyte FS. The doorbell write
    ; below then faults, the fault's vector is one the interrupt controller
    ; also uses, so it lands on a handler that acknowledges and returns — to
    ; the same instruction, for ever. From outside: the machine boots its
    ; freshly installed disk, reads for a second, and stops with the timer
    ; frozen and not one exit.
    ;
    ; The descriptor table register is the caller's too. A loader thunking
    ; down to real mode for a disk read expects its own table still loaded
    ; when it goes back up.
    push fs
    sub sp, 6
    mov bp, sp
    o32 sgdt [bp]
    call unreal_init
    push es
    push ds

    cmp byte [cs:hd_present], 0
    je .fail

    mov esi, eax                 ; the LBA, kept whole
    movzx edi, cx                ; how many sectors

    ; The buffer, as a linear address: a real-mode pair is base times sixteen
    ; plus offset, and the controller works in linear addresses only.
    xor eax, eax
    mov ax, es
    shl eax, 4
    and ebx, 0xFFFF
    add eax, ebx
    mov ebp, eax                 ; the buffer

    ; The structures are written through a normal real-mode segment; they are
    ; in the first megabyte, which is the whole reason they were put there.
    push EBDA_SEG
    pop ds

    ; Command header, slot zero: a five-dword command FIS, one region. The
    ; direction bit is the controller's own; the command in the FIS says the
    ; same thing to the drive, and both have to agree.
    mov eax, 5 | (1 << 16)
    cmp byte [cs:ahci_writing], 0
    je .header
    or eax, 1 << 6               ; host to device
.header:
    mov [0x00], eax
    mov dword [0x04], 0          ; bytes transferred, filled in by the card
    mov dword [0x08], AHCI_CT
    mov dword [0x0C], 0

    ; The command itself, at the front of the command table.
    mov bx, AHCI_CT - AHCI_CLB
    mov byte [bx + 0x00], 0x27   ; host-to-device register FIS
    mov byte [bx + 0x01], 0x80   ; ...carrying a command
    mov al, 0x25                 ; READ DMA EXT
    cmp byte [cs:ahci_writing], 0
    je .command
    mov al, 0x35                 ; WRITE DMA EXT
.command:
    mov [bx + 0x02], al
    mov byte [bx + 0x03], 0      ; features
    mov eax, esi
    mov [bx + 0x04], al          ; LBA 0..7
    shr eax, 8
    mov [bx + 0x05], al          ; 8..15
    shr eax, 8
    mov [bx + 0x06], al          ; 16..23
    mov byte [bx + 0x07], 0x40   ; device: LBA addressing
    mov eax, esi
    shr eax, 24
    mov [bx + 0x08], al          ; 24..31
    mov byte [bx + 0x09], 0      ; 32..39, which a firmware never reaches
    mov byte [bx + 0x0A], 0
    mov byte [bx + 0x0B], 0      ; features, high
    mov eax, edi
    mov [bx + 0x0C], al          ; sector count, low
    shr eax, 8
    mov [bx + 0x0D], al          ; and high
    mov byte [bx + 0x0E], 0
    mov byte [bx + 0x0F], 0

    ; The one region: where the data goes, and how much of it. The length is
    ; stored one less than it is, so a region can never describe nothing.
    mov bx, AHCI_CT + 0x80 - AHCI_CLB
    mov [bx + 0x00], ebp
    mov dword [bx + 0x04], 0
    mov dword [bx + 0x08], 0
    mov eax, edi
    shl eax, 9                   ; sectors to bytes
    dec eax
    mov [bx + 0x0C], eax

    pop ds
    push ds

    ; Ring the doorbell for slot zero, then wait for the card to clear it.
    mov eax, AHCI_PORT0 + 0x38
    mov dword [fs:eax], 1

    mov ecx, 0x01000000          ; a bound, so a card that never answers
.wait:                           ; does not hang the machine for ever
    mov eax, AHCI_PORT0 + 0x38
    mov eax, [fs:eax]
    test eax, 1
    jz .done
    dec ecx
    jnz .wait
    jmp .fail

.done:
    ; The task file: an error here means the command was refused.
    mov eax, AHCI_PORT0 + 0x20
    mov eax, [fs:eax]
    test eax, 0x01               ; ERR
    jnz .fail

    pop ds
    pop es
    mov bp, sp
    o32 lgdt [bp]
    add sp, 6
    pop fs
    popad
    clc
    ret
.fail:
    pop ds
    pop es
    mov bp, sp
    o32 lgdt [bp]
    add sp, 6
    pop fs
    popad
    stc
    ret

; ---------------------------------------------------------------------------
; Cylinder, head and sector in CX/DH, as INT 13h packs them, to an LBA in EAX.
;
; The cylinder's top two bits are carried in the sector byte, which is where a
; ten-bit number was fitted into eight when the call was defined.
;
; LBA = (C * heads + H) * sectors + (S - 1), with the geometry AH=08h reports:
; two hundred and fifty-five heads, sixty-three sectors. The two must agree,
; or everything past the first track lands somewhere other than where the
; caller meant — and the first track is the only part a loader reads before it
; starts trusting the rest.
; ---------------------------------------------------------------------------
chs_to_lba:
    movzx esi, ch
    movzx edi, cl
    mov eax, edi
    and eax, 0x00C0
    shl eax, 2
    add esi, eax                ; the whole cylinder
    and edi, 0x3F               ; the sector, numbered from one
    movzx eax, dh               ; the head

    imul esi, esi, 255
    add esi, eax
    imul esi, esi, 63
    add esi, edi
    dec esi
    mov eax, esi
    ret

; ---------------------------------------------------------------------------
; Sum the first sector handed back to a caller, and how many times we did.
;
; The kernel checksums this same sector through its own driver and compares it
; with what the loader recorded through us. It only calls the two the same
; disk when the sums agree — and until they do, the machine has no boot disk
; it can name and the installer refuses every drive on it. There is no way to
; see the loader's copy from here, so record ours: a sum that is not the sum
; of the sector as the driver reads it is the whole fault, and one that is
; means the fault is somewhere else entirely.
;
; ES:BX is the caller's buffer. Everything is preserved.
; ---------------------------------------------------------------------------
record_sector_sum:
    pushad
    push ds
    xor eax, eax
    mov si, bx
    mov cx, 128
.word:
    add eax, [es:si]
    add si, 4
    loop .word
    mov si, bx
    mov ebx, [es:si]            ; and the first four bytes of it
    mov si, DBG_SEG
    mov ds, si
    mov [0x1D0], eax
    mov [0x1D4], ebx
    inc word [0x1DA]            ; how many sectors were handed back this way
    pop ds
    popad
    ret

; ---------------------------------------------------------------------------
; Read sector zero of the hard disk, and say whether it worked.
;
; Nothing in the boot path reads the hard disk — the machine boots from the
; disc — so this side of INT 13h went untried until an operating system needed
; it. Windows' loader reads sector zero of drive 0x80 to decide the disk is one
; the firmware can reach, and a disk it cannot read is a disk it will not
; install to. What it says then is about the BIOS menu, not about a read that
; failed, so the failure has to be found here or not at all.
; ---------------------------------------------------------------------------
check_hard_disk:
    pusha
    push ds

    cmp byte [cs:hd_present], 0
    je .disc
    mov eax, 0x80
    call .read_one
    mov si, msg_hd_bad
    jc .say
    mov si, msg_hd_ok
    call print_string

    ; And the disc's volume descriptor, sixteen blocks in.
    ;
    ; This is the block an operating system reads to decide *which* disc it
    ; booted from — it checksums it through the firmware while loading, then
    ; again through its own driver once running, and only calls the two the
    ; same drive if the sums agree. Two reads of the same block that disagree
    ; leave the boot device unidentifiable, and Windows will not install to a
    ; disk on a machine whose boot device it cannot name. The block begins
    ; with the string "CD001", so a read that landed anywhere else shows.
.disc:
    mov al, [cs:boot_drive]
    cmp al, 0xE0
    jne .out
    movzx eax, al
    call .read_one
    mov si, msg_pvd_bad
    jc .say
    ; "CD001", one byte in.
    xor ax, ax
    mov ds, ax
    mov si, 0x7E01
    mov di, .cd001
    mov cx, 5
.cmp:
    lodsb
    cmp al, [cs:di]
    jne .say_bad
    inc di
    loop .cmp
    mov si, msg_pvd_ok
.say:
    call print_string
.out:
    pop ds
    popa
    ret
.say_bad:
    mov si, msg_pvd_bad
    jmp .say

; Read two blocks at LBA 16 of the drive in AL, through INT 13h rather than
; through the read underneath it — the call is the one an operating system
; makes, and the two have separate ways of being wrong. Two blocks because a
; loader asks for more than one, and a count handled wrongly stays invisible
; while the count is always one.
.read_one:
    push cs
    pop ds
    mov si, dap
    mov byte [si], 0x10
    mov byte [si + 1], 0
    mov word [si + 2], 2
    mov word [si + 4], 0x7E00       ; below the boot sector, and free
    mov word [si + 6], 0
    mov dword [si + 8], 16
    mov dword [si + 12], 0
    mov dl, al
    mov ah, 0x42
    int 0x13
    ret
.cd001: db "CD001"

; ---------------------------------------------------------------------------
; Read CX sectors from LBA EAX into ES:BX, choosing how by what was booted.
;
; Optical media answers packet commands; a hard disk answers plain ATA reads,
; and nothing answers both. Issuing the wrong one leaves a perfectly good disk
; reporting "no bootable device" — which is what an installed system did until
; this told the two apart.
; ---------------------------------------------------------------------------
; ---------------------------------------------------------------------------
; Write CX sectors to LBA EAX from ES:BX. Carry on failure.
;
; Only the hard disk can be written to. A disc refuses, which is what a real
; drive does with read-only media and what a caller is prepared for.
; ---------------------------------------------------------------------------
disk_write:
    cmp dl, 0x80
    je ahci_write
    stc
    ret

disk_read:
    ; The hard disk is a different controller entirely, so which drive was
    ; asked for decides more than which sector to fetch.
    cmp dl, 0x80
    je ahci_read
    cmp byte [cs:boot_drive], 0xE0
    je atapi_read
    ; fall through

; ---------------------------------------------------------------------------
; Plain ATA PIO read. CX sectors from LBA EAX into ES:BX. Carry on failure.
;
; Twenty-eight bit addressing, which reaches 128 GiB — past anything a
; bootloader asks this for, since by then the operating system has its own
; driver and stops calling here.
; ---------------------------------------------------------------------------
ata_read:
    pushad
    mov di, bx                  ; `insw` writes to ES:DI, not ES:BX
    movzx esi, cx               ; sectors still wanted
    mov ebx, eax                ; the LBA, kept whole across the loop
.sector:
    call ata_wait_ready
    jc .fail

    ; Drive and head: the top four bits of the address, LBA mode, master.
    mov dx, ATA_DATA + 6
    mov eax, ebx
    shr eax, 24
    and al, 0x0F
    or al, 0xE0
    out dx, al

    mov dx, ATA_DATA + 2        ; one sector at a time
    mov al, 1
    out dx, al

    mov dx, ATA_DATA + 3        ; address, low to high
    mov eax, ebx
    out dx, al
    mov dx, ATA_DATA + 4
    mov eax, ebx
    shr eax, 8
    out dx, al
    mov dx, ATA_DATA + 5
    mov eax, ebx
    shr eax, 16
    out dx, al

    mov dx, ATA_DATA + 7
    mov al, 0x20                ; READ SECTORS
    out dx, al

    call ata_wait_drq
    jc .fail

    mov cx, 256                 ; a sector, as words
    mov dx, ATA_DATA
    rep insw                    ; ES:DI advances as it goes

    inc ebx
    dec esi
    jnz .sector

    popad
    clc
    ret
.fail:
    popad
    stc
    ret

ata_wait_ready:
    push cx
    push dx
    mov dx, ATA_STATUS
    xor cx, cx
.spin:
    in al, dx
    test al, ATA_ST_BSY
    jz .ready
    dec cx
    jnz .spin
    stc
    pop dx
    pop cx
    ret
.ready:
    clc
    pop dx
    pop cx
    ret

; Wait for DRQ, or an error. Carry set on error or timeout.
ata_wait_drq:
    push cx
    push dx
    mov dx, ATA_STATUS
    xor cx, cx
.spin:
    in al, dx
    test al, ATA_ST_ERR
    jnz .err
    test al, ATA_ST_BSY
    jnz .again
    test al, ATA_ST_DRQ
    jnz .ok
.again:
    dec cx
    jnz .spin
.err:
    stc
    pop dx
    pop cx
    ret
.ok:
    clc
    pop dx
    pop cx
    ret

; Read CX sectors of 2048 bytes from LBA EAX into ES:BX.
; Carry set on failure.
atapi_read:
    push eax
    push bx
    push cx
    push dx
    push si

    or cx, cx
    jz .done_ok

.next:
    push cx
    push eax

    ; Select the device and announce the byte count we will take.
    mov dx, ATA_DRIVE
    mov al, 0xA0                ; master
    out dx, al
    call ata_wait_ready
    jc .fail_pop

    mov dx, ATA_FEATURES
    xor al, al                  ; no DMA, no overlap
    out dx, al
    mov dx, ATA_LBA1
    mov al, 0x00                ; byte count low  = 2048 & 0xFF
    out dx, al
    mov dx, ATA_LBA2
    mov al, 0x08                ; byte count high = 2048 >> 8
    out dx, al

    mov dx, ATA_COMMAND
    mov al, CMD_PACKET
    out dx, al

    call ata_wait_drq
    jc .fail_pop

    ; The 12-byte READ(12) command packet, big-endian LBA and length.
    pop eax
    push eax
    mov si, packet
    mov byte [cs:si], 0xA8      ; READ(12)
    mov byte [cs:si + 1], 0
    mov [cs:si + 2], ah         ; placeholder, filled below
    ; LBA, big-endian
    push eax
    bswap eax
    mov [cs:si + 2], eax
    pop eax
    ; one sector per packet, big-endian
    mov dword [cs:si + 6], 0x01000000
    mov word [cs:si + 10], 0

    ; The packet, as one string transfer. A word-at-a-time loop would cost a
    ; round trip out of the guest per word under hardware virtualisation;
    ; `rep outsw` is a single exit carrying the whole thing, which is what the
    ; repeat count in an I/O exit is for.
    mov dx, ATA_DATA
    push cx
    push si
    push ds
    push cs
    pop ds                      ; the packet lives in the ROM
    mov cx, 6                   ; twelve bytes
    rep outsw
    pop ds
    pop si
    pop cx

    call ata_wait_drq
    jc .fail_pop

    ; Pull 2048 bytes into ES:BX, as one string transfer for the same reason:
    ; a thousand separate `in` instructions is a thousand exits, and this is
    ; one. It is also what the controller expects — a sector is a burst.
    mov dx, ATA_DATA
    push cx
    push di
    mov di, bx
    mov cx, 1024                ; words
    rep insw
    mov bx, di                  ; the transfer advanced it
    pop di
    pop cx

    pop eax
    pop cx
    inc eax
    dec cx
    jnz .next

.done_ok:
    clc
    jmp .out

.fail_pop:
    pop eax
    pop cx
    stc
.out:
    pop si
    pop dx
    pop cx
    pop bx
    pop eax
    ret

packet: times 12 db 0
; A disk address packet of our own, for the reads the firmware makes of itself.
dap: times 16 db 0
; Which way the transfer under way goes. The controller needs telling and so
; does the drive, in two different places, and they have to agree.
ahci_writing: db 0

; ===========================================================================
; Text output straight to the VGA text buffer.
; ===========================================================================
vga_init:
    call vga_clear
    ret

vga_clear:
    push es
    push ax
    push cx
    push di
    mov ax, VGA_TEXT_SEG
    mov es, ax
    xor di, di
    mov ax, 0x0720              ; grey on black, space
    mov cx, 80 * 25
    rep stosw
    pop di
    pop cx
    pop ax
    pop es
    ret

; AL = character.
putchar:
    push ax
    push bx
    push cx
    push dx
    push di
    push es
    push ds

    mov cx, BDA_SEG
    mov ds, cx
    mov cx, VGA_TEXT_SEG
    mov es, cx

    cmp al, 13
    je .cr
    cmp al, 10
    je .lf
    cmp al, 8
    je .bs

    ; Write at the cursor.
    movzx di, byte [BDA_CURSOR + 1]
    imul di, 80
    movzx bx, byte [BDA_CURSOR]
    add di, bx
    shl di, 1
    mov ah, 0x07
    mov [es:di], ax

    ; Advance.
    mov bl, [BDA_CURSOR]
    inc bl
    cmp bl, 80
    jb .store_col
    mov bl, 0
    call newline_row
.store_col:
    mov [BDA_CURSOR], bl
    jmp .done

.cr:
    mov byte [BDA_CURSOR], 0
    jmp .done
.lf:
    call newline_row
    jmp .done
.bs:
    mov bl, [BDA_CURSOR]
    or bl, bl
    jz .done
    dec bl
    mov [BDA_CURSOR], bl
    jmp .done

.done:
    call vga_move_cursor
    pop ds
    pop es
    pop di
    pop dx
    pop cx
    pop bx
    pop ax
    ret

; DS must already be the BDA.
newline_row:
    push ax
    mov al, [BDA_CURSOR + 1]
    inc al
    cmp al, 25
    jb .store
    call scroll_up
    mov al, 24
.store:
    mov [BDA_CURSOR + 1], al
    pop ax
    ret

scroll_up:
    push ds
    push es
    push si
    push di
    push cx
    push ax
    mov ax, VGA_TEXT_SEG
    mov ds, ax
    mov es, ax
    xor di, di
    mov si, 160
    mov cx, 80 * 24
    rep movsw
    mov cx, 80
    mov ax, 0x0720
    rep stosw
    pop ax
    pop cx
    pop di
    pop si
    pop es
    pop ds
    ret

; Move the hardware cursor to the BDA position. DS must be the BDA.
vga_move_cursor:
    push ax
    push bx
    push dx
    movzx ax, byte [BDA_CURSOR + 1]
    imul ax, 80
    movzx bx, byte [BDA_CURSOR]
    add ax, bx
    mov bx, ax

    mov dx, 0x3D4
    mov al, 0x0E
    out dx, al
    mov dx, 0x3D5
    mov al, bh
    out dx, al

    mov dx, 0x3D4
    mov al, 0x0F
    out dx, al
    mov dx, 0x3D5
    mov al, bl
    out dx, al

    pop dx
    pop bx
    pop ax
    ret

; CS:SI = NUL-terminated string.
print_string:
    push ax
    push si
.next:
    mov al, [cs:si]
    or al, al
    jz .done
    inc si
    call putchar
    jmp .next
.done:
    pop si
    pop ax
    ret

int_ignore:
    iret

; No name in the banner. The ROM is mapped where the guest can read it, and
; an operating system scans it for text to report as the firmware's version.
msg_banner: db "System firmware", 13, 10, 0
msg_hd_ok: db "hard disk readable", 13, 10, 0
msg_hd_bad: db "hard disk UNREADABLE", 13, 10, 0
msg_pvd_ok: db "disc volume descriptor ok", 13, 10, 0
msg_pvd_bad: db "disc volume descriptor BAD", 13, 10, 0
msg_noboot: db "no bootable device", 13, 10, 0
msg_boot_disk: db "booting from the hard disk", 13, 10, 0

; ===========================================================================
; Everything below is at a fixed offset, because the VMM writes it before the
; guest starts and must not have to parse the ROM to find it. Code above may
; move freely; these may not.
; ===========================================================================

; --- 0xE000: the character generator ---------------------------------------
; Where a video BIOS has always kept its glyphs, and where this one is asked
; for them. Left blank here and filled in when the ROM is installed: a bitmap
; font is data rather than code, and the machine has a better idea than the
; assembler does of where to find one.
;
; This has to be declared before the memory map even though it sits below it,
; because `times` pads from wherever the assembler currently is and cannot go
; backwards.
    times 0xE000 - ($ - $$) db 0
vga_font:
    times 4096 db 0

; --- 0xF000: the memory map ------------------------------------------------
; In the exact 20-byte format E820 returns: base (8), length (8), type (4).
; The VMM authors it because the VMM is what knows the layout — how much RAM,
; where the PCI hole falls, which windows are reserved. Sixty-four entries is
; far more than a PC needs and costs a kilobyte of ROM.
    times 0xF000 - ($ - $$) db 0
e820_count: db 0
            db 0
e820_table: times E820_MAX * 20 db 0

; --- 0xFF00: the boot parameters -------------------------------------------
; Which sector the boot image lives at, how long it is, and the drive number
; to report to whatever it loads.
    times 0xFF00 - ($ - $$) db 0
params:
boot_lba:      dd 0
boot_sectors:  dw 0
boot_drive:    db 0xE0
               db 0
boot_catalog:  dd 0
boot_virt_sec: dw 0
; Whether the SATA controller has a disk on it. Discovered at start-up rather
; than told to us, because the firmware can simply ask.
hd_present:    db 0
               db 0
; How many sectors that disk has.
;
; Told to us rather than asked for: reading it would mean an IDENTIFY through
; the controller, and the VMM already knows. It matters because an operating
; system's installer asks the firmware how large its boot disk is and compares
; the answer with what its own driver found — a disk the firmware cannot
; describe is one it decides the machine cannot boot from, whatever the driver
; says. That is the "this computer's hardware may not support booting to this
; disk" that Windows shows over a disk it can otherwise see perfectly.
hd_sectors:    dq 0
; And how many 2048-byte blocks the disc has, for the same reason. A drive the
; firmware describes as a forty-gigabyte fixed disk when it is a disc is a
; drive an operating system cannot place: Windows resolved its own boot device
; to `multi(0)disk(0)cdrom(0)`, could not match that against anything the
; firmware had described, and concluded the machine has no boot device at all.
cd_blocks:     dq 0

; ---------------------------------------------------------------------------
; The reset vector: the last sixteen bytes of the segment.
; ---------------------------------------------------------------------------
    times 0xFFF0 - ($ - $$) db 0
reset_vector:
    jmp ROM_SEG:init
    times 0x10000 - ($ - $$) db 0
