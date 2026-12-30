type(ML620909)
model large, near
romwindow 0,08fffh
extrn data near:_linear_input
public _dot8
public _dot4
public _dot3
public _temperature_gap

load_pair macro
    l er6,[er12]
    add er12,#2
endm

add_byte_product macro product
    add er8,product
    addc r10,#0
    if WIDE_DOT
        addc r11,#0
    endif
endm

pair8 macro weight,second
    load_pair
    mov r4,second
    mul weight,r6
    add_byte_product weight
    mul er4,r7
    add_byte_product er4
endm

group8 macro
    l xr0,DSR:[ea+]
    pair8 er0,r1
    pair8 er2,r3
endm

pair4 macro packed
    load_pair
    mov r4,packed
    and r4,#15
    mul er4,r6
    add er8,er4
    addc r10,#0
    srl packed,#4
    mov r4,packed
    mul er4,r7
    add er8,er4
    addc r10,#0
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
    tb r14.0
    beq dot8_loop
    group8
    add r14,#-1
    beq dot8_done
dot8_loop:
    group8
    group8
    add r14,#-2
    bne dot8_loop
dot8_done:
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

_temperature_gap:
    push xr4
    mov r3,#100
    mov r4,r0
    mul er4,r3
    mov r6,r1
    mul er6,r3
    add r6,r5
    addc r7,#0
    mov r3,r2
    srl r3,#1
    add r4,r3
    addc r6,#0
    addc r7,#0
    cmp r7,r2
    bge zero_mass
    mov r3,r2
    div er6,r3
    mov r0,r4
    mov r1,r3
    div er0,r2
    mov r1,r6
    pop xr4
    rt
zero_mass:
    mov r0,#0
    mov r1,#12
    pop xr4
    rt
end
