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
%define BDA_CURSOR       0x50   ; cursor position, page 0
%define BDA_VIDEO_MODE   0x49
%define BDA_VIDEO_COLS   0x4A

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

    mov si, msg_banner
    call print_string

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
    mov di, 0x19 * 4
    mov word [es:di], int19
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
    call scan_to_ascii          ; AL = ascii, AH = scan code
    or al, al
    jz .done                    ; a release, or a key with no character

    mov bx, [0x1C]              ; tail
    push bx
    add bx, 2
    cmp bx, 0x3E                ; past the end of the buffer?
    jb .no_wrap
    mov bx, 0x1E
.no_wrap:
    cmp bx, [0x1A]              ; would it meet the head? then it is full
    je .full
    mov [0x1C], bx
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
    mov word [BDA_EQUIP], 0x0021    ; 80x25 colour, one diskette, coprocessor
    mov word [BDA_MEM_KB], 640
    mov word [BDA_CURSOR], 0
    mov byte [BDA_VIDEO_MODE], 3
    mov word [BDA_VIDEO_COLS], 80
    pop ds
    ret

; ===========================================================================
; INT 10h — video.
; ===========================================================================
int10:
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
int16:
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
    mov bx, [0x1A]              ; head
    cmp bx, [0x1C]              ; tail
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
    cmp bx, 0x3E
    jb .stored
    mov bx, 0x1E
.stored:
    mov [0x1A], bx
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
    mov bx, [0x1A]
    cmp bx, [0x1C]
    je .empty
    mov ax, [bx]
    pop bx
    pop ds
    ; Return with ZF clear. `or` on a non-zero word does that, and every
    ; entry in the buffer has a non-zero character by construction.
    or ax, ax
    retf 2                      ; drop the caller's flags: ZF is the answer
.empty:
    pop bx
    pop ds
    xor ax, ax
    ; ZF set, meaning nothing is waiting.
    cmp ax, ax
    retf 2

.shift_flags:
    xor ax, ax
    iret

; AL = scan code in; AL = ASCII, AH = scan code out.
scan_to_ascii:
    push bx
    mov ah, al                  ; keep the scan code
    test al, 0x80               ; a release, not a press
    jnz .none
    movzx bx, al
    cmp bx, scan_table_len
    jae .none
    add bx, scan_table
    mov al, [cs:bx]
    pop bx
    ret
.none:
    xor al, al
    pop bx
    ret

; Set 1 scan codes to ASCII, enough for a boot prompt and a login.
scan_table:
    db 0,    27,  '1', '2', '3', '4', '5', '6'   ; 00-07
    db '7',  '8', '9', '0', '-', '=', 8,   9     ; 08-0F
    db 'q',  'w', 'e', 'r', 't', 'y', 'u', 'i'   ; 10-17
    db 'o',  'p', '[', ']', 13,  0,   'a', 's'   ; 18-1F
    db 'd',  'f', 'g', 'h', 'j', 'k', 'l', ';'   ; 20-27
    db 39,   '`', 0,   92,  'z', 'x', 'c', 'v'   ; 28-2F
    db 'b',  'n', 'm', ',', '.', '/', 0,   '*'   ; 30-37
    db 0,    ' ', 0,   0,   0,   0,   0,   0     ; 38-3F
scan_table_len equ $ - scan_table

; ===========================================================================
; INT 19h — boot: load the first sector of the boot device and jump to it.
; ===========================================================================
int19:
    ; El Torito no-emulation boot: the loader lives at the sector the boot
    ; catalogue named, which the VMM has already resolved for us and left in
    ; the ROM's parameter block. Read it into 0000:7C00 and enter it.
    mov ax, 0
    mov es, ax
    mov bx, 0x7C00

    mov eax, [cs:boot_lba]
    mov cx, [cs:boot_sectors]
    call disk_read

    jc .fail

    ; DL is the drive the loader will ask about later.
    mov dl, [cs:boot_drive]
    xor ax, ax
    mov ds, ax
    mov es, ax
    jmp 0x0000:0x7C00

.fail:
    mov si, msg_noboot
    call print_string
.halt:
    hlt
    jmp .halt

; ===========================================================================
; INT 13h — disk, through the ATAPI controller.
; ===========================================================================
int13:
    ; One drive exists, and it is the one the machine booted from. Answering
    ; for every number a caller tries is not harmless: a loader probes
    ; downwards to find its own device, and a BIOS that says yes to all of
    ; them sends it round that loop for ever.
    cmp ah, 0x00                ; reset is accepted for any drive
    je .reset
    push ax
    mov al, [cs:boot_drive]
    cmp dl, al
    pop ax
    jne .no_such_drive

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
    cmp ah, 0x02
    je .chs_read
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
    mov byte [es:di], 13        ; packet size
    mov byte [es:di + 1], 0     ; no emulation
    mov eax, [cs:boot_catalog]
    mov [es:di + 2], eax
    mov eax, [cs:boot_lba]
    mov [es:di + 6], ax         ; the image's sector, low sixteen bits
    mov ax, [cs:boot_virt_sec]
    mov [es:di + 8], ax         ; length, in 512-byte virtual sectors
    mov word [es:di + 10], 0x07C0   ; where it was loaded
    mov byte [es:di + 12], 0    ; non-emulation boot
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
    ; 1023 cylinders, 255 heads, 63 sectors, one drive. The loader addresses
    ; by LBA; this only has to be self-consistent.
    mov ch, 0xFF                ; low eight bits of the maximum cylinder
    mov cl, 0xFF                ; sectors 1-63, and the cylinder's top bits
    mov dh, 0xFF                ; maximum head
    mov dl, 1                   ; drives attached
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

    pop eax
    pop cx
    pop bx
    pop es
    jc .read_fail
    clc
    mov ah, 0
    jmp int13_ret

.chs_read:
    ; The loader reaches for LBA on an ATAPI device; CHS is refused rather
    ; than guessed at, which is what a real ATAPI BIOS does too.
    stc
    mov ah, 0x01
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
; ---------------------------------------------------------------------------
; Read CX sectors from LBA EAX into ES:BX, choosing how by what was booted.
;
; Optical media answers packet commands; a hard disk answers plain ATA reads,
; and nothing answers both. Issuing the wrong one leaves a perfectly good disk
; reporting "no bootable device" — which is what an installed system did until
; this told the two apart.
; ---------------------------------------------------------------------------
disk_read:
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

msg_banner: db "beemu firmware", 13, 10, 0
msg_noboot: db "no bootable device", 13, 10, 0

; ===========================================================================
; Everything below is at a fixed offset, because the VMM writes it before the
; guest starts and must not have to parse the ROM to find it. Code above may
; move freely; these may not.
; ===========================================================================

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

; ---------------------------------------------------------------------------
; The reset vector: the last sixteen bytes of the segment.
; ---------------------------------------------------------------------------
    times 0xFFF0 - ($ - $$) db 0
reset_vector:
    jmp ROM_SEG:init
    times 0x10000 - ($ - $$) db 0
