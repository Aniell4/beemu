; beemu Phase 0 boot sector: print "HELLO" to the VGA text buffer.
;
; Assembled by nasm to a flat 512-byte MBR (build.rs). Loaded by the vmm at
; 0000:7C00 with the BIOS-standard real-mode state (CS=0, IP=0x7C00, segment
; registers 0, SP=0x7C00). Uses only the Phase-0 instruction set.

[BITS 16]
[ORG 0x7C00]

start:
    cli
    xor ax, ax
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov sp, 0x7C00

    ; DS:SI -> message (in the MBR itself), ES -> VGA text segment 0xB800.
    mov si, msg
    mov ax, 0xB800
    mov es, ax
    xor di, di
    mov cx, msg_len
    mov ah, 0x07            ; attribute: light gray on black

.loop:
    lodsb                   ; al = [ds:si] ; si++
    stosw                   ; [es:di] = ax (char, attr) ; di += 2
    loop .loop

    hlt
    jmp $

msg:    db "HELLO"
msg_len equ $ - msg

times 510-($-$$) db 0
dw 0xAA55
