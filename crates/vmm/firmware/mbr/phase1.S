; beemu Phase 1 boot sector: print a prompt, read a key, echo it.
;
; Demonstrates: BIOS INT 10h (teletype), INT 16h (keyboard), UART serial
; output (OUT to port 0x3F8), PIT timer interrupts (IRQ 0), and the
; interactive run loop.
;
; Assembled by nasm to a flat 512-byte MBR (build.rs). Loaded at 0000:7C00.

[BITS 16]
[ORG 0x7C00]

start:
    cli
    xor ax, ax
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov sp, 0x7C00
    sti

    ; Send a debug message to the UART (COM1).
    mov si, dbg_msg
    call uart_print

    ; Print the prompt via BIOS INT 10h teletype.
    mov si, prompt
    call print_string

    ; Main loop: read a key, echo it, repeat.
.loop:
    mov ah, 0x00
    int 0x16           ; AL = ASCII, AH = scancode

    ; Echo the character to the screen.
    mov ah, 0x0E
    int 0x10

    ; Also send it to the UART.
    mov dx, 0x3F8
    out dx, al

    ; Print a newline after each key for readability.
    mov al, 0x0D
    mov ah, 0x0E
    int 0x10
    mov al, 0x0A
    int 0x10

    jmp .loop

; Print a null-terminated string via INT 10h AH=0Eh (teletype).
; SI = pointer to string (DS:SI).
print_string:
    lodsb              ; AL = [DS:SI]; SI++
    test al, al
    jz .ps_done
    mov ah, 0x0E
    int 0x10
    jmp print_string
.ps_done:
    ret

; Print a null-terminated string to the UART (COM1, port 0x3F8).
; SI = pointer to string.
uart_print:
    lodsb
    test al, al
    jz .up_done
    mov dx, 0x3F8
    out dx, al
    jmp uart_print
.up_done:
    ret

prompt:     db "beemu Phase 1 - press a key: ", 0
dbg_msg:    db "beemu: UART debug active", 0x0D, 0x0A, 0

times 510-($-$$) db 0
dw 0xAA55
