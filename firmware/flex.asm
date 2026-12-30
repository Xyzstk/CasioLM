type(ML620909)
model large, near
romwindow 0,08fffh
extrn data near:_linear_input
public _dot8
public _dot4
public _dot3

load_pair macro
    l er6,[er12]
    add er12,#2
endm

step_mac macro weight,activation
    mov r4,weight
    mul er4,activation
    add er8,er4
    addc r10,#0
    addc r11,#0
endm

pair4 macro packed
    load_pair
    mov r4,packed
    and r4,#15
    mul er4,r6
    add er8,er4
    addc r10,#0
    srl packed,#4
    step_mac packed,r7
endm

start_dot macro
    push xr4
    push qr8
    lea [er0]
    st r2,DSR
    mov r12,#byte1 offset _linear_input
    mov r13,#byte2 offset _linear_input
    mov er8,#0
    mov er10,#0
    mov r14,r3
endm

kernels segment code #0
rseg kernels
_dot8:
    start_dot
dot8_loop:
    l xr0,DSR:[ea+]
    load_pair
    step_mac r0,r6
    step_mac r1,r7
    load_pair
    step_mac r2,r6
    step_mac r3,r7
    add r14,#-1
    bne dot8_loop
    b done_mac

_dot4:
    start_dot
dot4_loop:
    l er0,DSR:[ea+]
    pair4 r0
    pair4 r1
    add r14,#-1
    bne dot4_loop
    b done_mac

tri_mac macro activation
    mov r4,r0
    and r4,#7
    mul er4,activation
    add er8,er4
    addc r10,#0
    srlc r0,#3
    srlc r1,#3
    srl r2,#3
endm

_dot3:
    start_dot
    srl r14,#1
dot3_loop:
    l r0,DSR:[ea+]
    l r1,DSR:[ea+]
    l r2,DSR:[ea+]
    rept 4
        load_pair
        tri_mac r6
        tri_mac r7
    endm
    add r14,#-1
    bne dot3_loop
done_mac:
    mov er0,er8
    mov er2,er10
    pop qr8
    pop xr4
    rt
end
