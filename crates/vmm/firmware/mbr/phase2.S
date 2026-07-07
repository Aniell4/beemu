; beemu Phase 2 kernel: a minimal 32-bit protected-mode shell.
;
; Demonstrates: GDT + PM transition, VGA text, ATA disk read, keyboard echo.
; Fits in 512 bytes by keeping VGA routines minimal and using a fixed cursor.

[BITS 16]
[ORG 0x7C00]

start:
    cli
    xor ax, ax
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov sp, 0x7C00
    lgdt [gdtr32]
    mov eax, cr0
    or eax, 1
    mov cr0, eax
    jmp 0x08:pm

[BITS 32]
pm:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov esp, 0x90000

    ; Clear screen
    mov edi, 0xB8000
    mov ecx, 80*25
    mov eax, 0x07200720
    rep stosd

    ; Print banner at row 0
    mov esi, banner
    mov edi, 0xB8000
    call puts

    ; Read disk sector 0 into 0x10000
    mov edi, 0x10000
    call read_sector0

    ; Print first 16 bytes of sector as hex at row 2
    mov esi, 0x10000
    mov edi, 0xB8000 + 2*80*2  ; row 2
    mov ecx, 16
.hexloop:
    lodsb
    mov bl, al
    shr al, 4
    call hexnib
    mov al, bl
    and al, 0x0F
    call hexnib
    mov al, ' '
    stosb
    inc edi
    loop .hexloop

    ; Print prompt at row 4
    mov esi, prompt
    mov edi, 0xB8000 + 4*80*2
    call puts

    ; Shell loop: poll keyboard, echo ASCII
    mov edi, 0xB8000 + 5*80*2   ; cursor at row 5
.shell:
    in al, 0x64
    test al, 1
    jz .shell
    in al, 0x60
    test al, 0x80
    jnz .shell
    movzx eax, al
    mov al, [scantab + eax]
    test al, al
    jz .shell
    stosb
    mov byte [edi], 0x07
    inc edi
    jmp .shell

; puts: print null-terminated string from ESI to EDI (VGA text buffer).
; EDI is advanced. Each char: byte + attr(0x07).
puts:
    lodsb
    test al, al
    jz .ret
    stosb
    mov byte [edi], 0x07
    inc edi
    jmp puts
.ret:
    ret

; hexnib: print low nibble of AL as hex digit to EDI.
hexnib:
    add al, '0'
    cmp al, '9'
    jle .h1
    add al, 7
.h1:
    stosb
    mov byte [edi], 0x07
    inc edi
    ret

; read_sector0: read LBA0 into [EDI] via ATA PIO (256 words).
read_sector0:
    push eax
    push ecx
    push edx
    push edi
    mov dx, 0x1F2
    mov al, 1
    out dx, al
    mov dx, 0x1F3
    xor al, al
    out dx, al
    inc dx              ; 0x1F4
    out dx, al
    inc dx              ; 0x1F5
    out dx, al
    mov dx, 0x1F6
    mov al, 0xE0
    out dx, al
    mov dx, 0x1F7
    mov al, 0x20        ; READ SECTORS
    out dx, al
.wait:
    in al, dx
    test al, 0x08       ; DRQ
    jz .wait
    pop edi
    mov ecx, 256
    mov dx, 0x1F0
    rep insw
    pop edx
    pop ecx
    pop eax
    ret

align 8
gdt32:
    dq 0
    dw 0xFFFF, 0x0000
    db 0x00, 0x9A, 0xCF, 0x00
    dw 0xFFFF, 0x0000
    db 0x00, 0x92, 0xCF, 0x00
gdtr32:
    dw $ - gdt32 - 1
    dd gdt32

banner:  db "beemu Phase 2 — 32-bit PM", 0
prompt:  db "beemu> ", 0

scantab:
    db 0,0x1B,'1','2','3','4','5','6','7','8','9','0','-','=',0x08,0x09
    db 'q','w','e','r','t','y','u','i','o','p','[',']',0x0D,0,'a','s'
    db 'd','f','g','h','j','k','l',';',"'",'`',0,'\','z','x','c','v','b'
    db 'n','m',',','.','/',0,'*',0,' ',0,0,0,0,0,0,0

times 510-($-$$) db 0
dw 0xAA55
