type(ML620909)
model large, near
romwindow 0,08fffh
extrn data near:_denominator
public _quotient

div_step macro
    local keep
    add er0,er0
    addc r2,r2
    addc r3,r3
    addc r4,r4
    cmp r2,r6
    cmpc r3,r7
    cmpc r4,r8
    blt keep
    sub r2,r6
    subc r3,r7
    subc r4,r8
    add r0,#1
keep:
endm

binary_ops segment code #0
rseg binary_ops
_quotient:
    push xr4
    push er8
    l er6,near _denominator
    l r8,near _denominator+2
    mov r4,#0
    rept 16
        div_step
    endm
    pop er8
    pop xr4
    rt
end
