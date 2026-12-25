type(ML620909)
model large, near
romwindow 0,08fffh
extrn code far:_main
extrn data near:_$$SP
public $$start_up

cseg #0 at 0
    dw _$$SP
cseg #0 at 4
    dw $$start_up
    dw interrupt_return
    rept 124
        dw interrupt_return
    endm

cseg #0 at 100h
$$start_up:
    di
    if CLOCK_PROFILE
        mov r0,#01h
        st r0,FLASHSLF
    endif
    mov r0,#081h
    st r0,FCON
    mov er0,#0
    mov er2,#0
    mov er4,#0
    mov er6,#0
    mov r8,#0
    mov r9,#0ch
    lea 09000h
zero_ram:
    st qr0,[ea+]
    add er8,#-1
    bne zero_ram
    b _main
interrupt_return:
    rti
    if CLOCK_PROFILE
        cseg #0 at 0FFF0h
        db 075h,002h,01Eh,00Ch,044h,000h,032h,037h
        db 03Bh,021h,010h,000h,07Ch,000h,000h,000h
    endif
end
