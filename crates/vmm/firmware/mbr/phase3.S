; beemu Phase 3 kernel: 64-bit long-mode test with LAPIC timer.
;
; This kernel demonstrates the full Phase 3 feature set:
; - Real → protected → long mode transition via PAE paging
; - LAPIC timer interrupt handling
; - Serial output via UART (COM1)
; - VGA text output
;
; Assembled by nasm to a flat 512-byte MBR.

[BITS 16]
[ORG 0x7C00]

start:
    cli
    xor ax, ax
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov sp, 0x7C00

    ; Load GDT
    lgdt [gdtr32]

    ; Enable PAE
    mov eax, cr4
    or eax, 0x20
    mov cr4, eax

    ; Set EFER.LME
    mov ecx, 0xC0000080
    rdmsr
    or eax, 0x100
    wrmsr

    ; Set CR3 (page tables set up in memory)
    mov eax, 0x10000
    mov cr3, eax

    ; Enable paging + protected mode
    mov eax, cr0
    or eax, 0x80000001
    mov cr0, eax

    ; Far jump to 64-bit code segment
    ; After enabling PE+PG+LME, we're in 32-bit compatibility mode.
    ; The far JMP needs a 32-bit offset (66 EA off32 sel16).
    db 0x66, 0xEA
    dd long_mode
    dw 0x08

[BITS 64]
long_mode:
    ; Load data segments
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov rsp, 0x90000

    ; Clear screen
    mov edi, 0xB8000
    mov ecx, 80*25
    mov eax, 0x07200720
    rep stosd

    ; Print banner via serial
    mov rsi, banner
    call serial_puts

    ; Print to VGA
    mov rsi, banner
    mov edi, 0xB8000
    call vga_puts

    ; Enable LAPIC: set SVR with vector 0xFF
    mov rax, 0xFEE00000
    mov dword [rax + 0xF0], 0x100 | 0xFF

    ; Program LAPIC timer: vector 0x20, one-shot
    mov dword [rax + 0x320], 0x20
    ; Set divide = 1
    mov dword [rax + 0x3E0], 0x0B
    ; Set initial count
    mov dword [rax + 0x380], 1000000

    ; Wait for timer interrupt
    sti
.hang:
    hlt
    ; After timer fires, print a message
    mov rsi, timer_msg
    call serial_puts
    mov rsi, timer_msg
    mov edi, 0xB8000 + 160  ; row 1
    call vga_puts
    cli
    hlt

; serial_puts: print null-terminated string from RSI to COM1.
serial_puts:
    push rax
    push rsi
.loop:
    lodsb
    test al, al
    jz .done
    mov dx, 0x3F8
    out dx, al
    jmp .loop
.done:
    pop rsi
    pop rax
    ret

; vga_puts: print null-terminated string from RSI to VGA at EDI.
vga_puts:
    push rax
    push rsi
.loop:
    lodsb
    test al, al
    jz .done
    stosb
    mov byte [rdi], 0x07
    inc rdi
    jmp .loop
.done:
    pop rsi
    pop rax
    ret

align 8
gdt32:
    dq 0
    dw 0xFFFF, 0x0000
    db 0x00, 0x9A, 0xA0, 0x00  ; 64-bit code (L=1)
    dw 0xFFFF, 0x0000
    db 0x00, 0x92, 0xCF, 0x00  ; data
gdtr32:
    dw $ - gdt32 - 1
    dd gdt32

banner:     db "beemu Phase 3 — 64-bit long mode with LAPIC", 0x0D, 0x0A, 0
timer_msg:  db "LAPIC timer interrupt received!", 0x0D, 0x0A, 0

times 510-($-$$) db 0
dw 0xAA55
