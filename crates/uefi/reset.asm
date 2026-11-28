; The UEFI firmware's reset stub: the last page of flash.
;
; The processor comes out of reset in real mode with CS based at ffff0000,
; so its first fetch is at fffffff0 — the jump at the end of this page. From
; there this takes it to long mode, copies the firmware image out of flash
; into the top of the memory below 4 GiB, applies the image's relocations for
; the address it landed at, and calls it. Nothing here knows anything the
; image does not also know; the constants are crate::layout's.
;
; Assembled by the VMM's build script with `nasm -f bin`. It must be exactly
; one page: the build checks.

FLASH_BASE      equ 0xFF000000
HANDOFF         equ FLASH_BASE + 0x50000
IMAGE           equ FLASH_BASE + 0x100000
REGION_LEN      equ 0x800000
REGION_STACK    equ 0x200000
REGION_IMAGE    equ 0x200000
IMAGE_HEADER    equ 64

; Offsets in a real-mode segment based at ffff0000.
%define SEG(x) ((x) - 0xFFFF0000)

        org 0xFFFFF000

; --- 16-bit ---------------------------------------------------------------
        bits 16
start16:
        cli
        cld
        ; Code and data segments the stub's GDT describes. lgdt with an
        ; operand-size prefix takes a 32-bit base, which is what a GDT living
        ; in flash at fffffxxx needs.
        o32 lgdt [cs:SEG(gdt_desc)]
        mov eax, cr0
        ; Protection on, caches on: the processor resets with them off, and
        ; nothing past this point wants that.
        and eax, 0x9FFFFFFF
        or al, 1
        mov cr0, eax
        jmp dword 0x08:start32

; --- 32-bit ---------------------------------------------------------------
        bits 32
start32:
        mov ax, 0x10
        mov ds, ax
        mov es, ax
        mov ss, ax
        xor ax, ax
        mov fs, ax
        mov gs, ax

        ; Where the firmware's region goes: the top of the memory below
        ; 4 GiB, less the region, rounded down to two megabytes.
        mov eax, [HANDOFF + 8]
        sub eax, REGION_LEN
        and eax, 0xFFE00000
        mov ebp, eax

        ; Page tables at the bottom of the region: a PML4, a PDPT and four
        ; page directories of 2 MiB pages, mapping the first 4 GiB as they
        ; are. The firmware builds its own once it knows how much memory
        ; there is above that.
        mov edi, ebp
        mov ecx, 0x6000 / 4
        xor eax, eax
        rep stosd
        lea eax, [ebp + 0x1000 + 3]
        mov [ebp], eax
        lea edi, [ebp + 0x1000]
        lea eax, [ebp + 0x2000 + 3]
        mov ecx, 4
.pdpt:  mov [edi], eax
        add eax, 0x1000
        add edi, 8
        loop .pdpt
        lea edi, [ebp + 0x2000]
        xor eax, eax
        mov ecx, 2048
.pd:    mov edx, eax
        or edx, 0x83
        mov [edi], edx
        add eax, 0x200000
        add edi, 8
        loop .pd

        mov cr3, ebp
        ; PAE, and the bits that say the SSE state is saved by whoever
        ; switches tasks: loaders are compiled to use SSE and the
        ; specification promises them it is on.
        mov eax, cr4
        or eax, (1 << 5) | (1 << 9) | (1 << 10)
        mov cr4, eax
        ; Long mode, and no-execute: a loader's page tables carry the
        ; no-execute bit, which is a reserved bit — and a fault — without it.
        mov ecx, 0xC0000080
        rdmsr
        or eax, (1 << 8) | (1 << 11)
        wrmsr
        ; Paging on; the FPU reports its errors as exceptions, as every
        ; operating system expects, and is not emulated.
        mov eax, cr0
        and eax, ~(1 << 2)
        or eax, (1 << 31) | (1 << 5) | (1 << 1)
        mov cr0, eax
        jmp 0x18:start64

; --- 64-bit ---------------------------------------------------------------
        bits 64
start64:
        mov ax, 0x10
        mov ds, ax
        mov es, ax
        mov ss, ax

        ; Addresses near the top of the 32-bit space go through a register:
        ; a bare 32-bit displacement is sign-extended in long mode, and
        ; ff100000 becomes ffffffffff100000.
        mov rsi, IMAGE
        mov ecx, [rsi + 8]              ; bytes in flash
        mov edx, [rsi + 12]             ; bytes in memory
        lea rbx, [rbp + REGION_IMAGE]
        mov rdi, rbx
        add rsi, IMAGE_HEADER
        rep movsb
        ; The rest is .bss.
        mov ecx, edx
        mov rsi, IMAGE
        sub ecx, [rsi + 8]
        xor eax, eax
        rep stosb

        ; Every place in the image that holds an address holds it relative
        ; to the image's start; add where the start is.
        mov rsi, IMAGE
        mov ecx, [rsi + 20]             ; how many
        mov eax, [rsi + 8]
        add eax, 7
        and eax, ~7
        add rax, IMAGE_HEADER
        add rsi, rax
.reloc: test ecx, ecx
        jz .relocated
        mov eax, [rsi]
        add [rbx + rax], rbx
        add rsi, 4
        dec ecx
        jmp .reloc
.relocated:

        lea rsp, [rbp + REGION_STACK]
        fninit
        push 0x1F80
        ldmxcsr [rsp]
        pop rax

        mov rcx, HANDOFF                ; the machine
        ; (HANDOFF is checked against crate::layout by the VMM's tests.)
        mov rdx, rbx                    ; where the image is
        mov r8, rbp                     ; where the region is
        mov rsi, IMAGE
        mov eax, [rsi + 16]
        add rax, rbx
        sub rsp, 32
        call rax
.dead:  hlt
        jmp .dead

; --- descriptors -----------------------------------------------------------
        align 8
gdt:
        dq 0
        dq 0x00CF9B000000FFFF           ; 08: 32-bit code
        dq 0x00CF93000000FFFF           ; 10: data
        dq 0x00AF9B000000FFFF           ; 18: 64-bit code
gdt_end:
        ; The accessed bits are set already: the processor writes them when
        ; a selector is loaded, and this table is in flash, where the write
        ; goes nowhere.
gdt_desc:
        dw gdt_end - gdt - 1
        dd gdt

; --- the reset vector -------------------------------------------------------
        times 0xFF0 - ($ - $$) db 0xCC
        bits 16
reset:
        jmp start16
        times 0x1000 - ($ - $$) db 0xCC
