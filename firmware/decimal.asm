type(ML620909)
model large, near
romwindow 0,08fffh
extrn table near:_decimal_low
extrn table near:_decimal_mid
extrn table near:_decimal_high
extrn table near:_decimal_top
extrn table near:_binary_low
extrn table near:_binary_mid
extrn table near:_binary_high
extrn data near:_denominator
public _set_denominator
public _quotient

convert_input macro
    mov r4,#0a0h
    st r4,0f400h
    mov r4,#0a1h
    st r4,0f400h
    mov r4,r3
    mov r5,#0
    add er4,er4
    add er4,er4
    add er4,er4
    lea offset _decimal_top[er4]
    l xr4,[ea+]
    st er4,0f480h
    st er6,0f482h
    l er4,[ea]
    st er4,0f484h
    mov r4,r0
    mov r5,#0
    add er4,er4
    l er4,near _decimal_low[er4]
    st er4,0f4a0h
    mov r3,#014h
    st r3,0f400h
    mov r4,r1
    mov r5,#0
    add er4,er4
    add er4,er4
    lea offset _decimal_mid[er4]
    l xr4,[ea]
    st er4,0f4a0h
    st er6,0f4a2h
    st r3,0f400h
    mov r4,r2
    mov r5,#0
    add er4,er4
    add er4,er4
    lea offset _decimal_high[er4]
    l xr4,[ea]
    st er4,0f4a0h
    st er6,0f4a2h
    st r3,0f400h
endm

decimal_ops segment code #0
rseg decimal_ops
_set_denominator:
    push xr4
    mov r4,#6
    st r4,0f402h
    mov r4,#4
    st r4,0f404h
    convert_input
    l er0,0f480h
    l er2,0f482h
    st er0,near _denominator
    st er2,near _denominator+2
    pop xr4
    rt

_quotient:
    push xr4
    convert_input
    mov er0,#0
    st er0,0f4a0h
    l er4,near _denominator
    l er6,near _denominator+2
    st er4,0f4a2h
    st er6,0f4a4h
    mov r2,#4
    st r2,0f405h
    st r0,0f400h
    l er0,0f480h
    l r2,0f482h
    mov r4,r0
    mov r5,#0
    add er4,er4
    l er6,near _binary_low[er4]
    mov r4,r1
    mov r5,#0
    add er4,er4
    l er0,near _binary_mid[er4]
    add er6,er0
    mov r3,#0
    add er2,er2
    l er0,near _binary_high[er2]
    add er0,er6
    pop xr4
    rt
end
