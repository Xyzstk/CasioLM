type(ML620909)
model large, near
romwindow 0,08fffh
extrn code : __uldivu8lw

cseg #0 at 0
    dw 0effeh
    dw probe_start

begin_loop macro marker,dest
    mov r14,#marker
    st r14,09000h
    mov r10,#0
    mov r11,#dest
    mov r12,#0
endm

next_item macro label,step
    add er10,#step
    add r12,#-1
    bne label
endm

mul_bcd macro
    st er0,0f480h
    st er4,0f4a0h
    st er6,0f4a2h
    st r8,0f405h
    st r9,0f400h
    l er0,0f4a0h
    l er2,0f4a2h
endm

div_bcd macro
    lea offset decimal_divisor
    l qr0,[ea]
    lea 0f4a0h
    st qr0,[ea]
    st r8,0f405h
    st r9,0f400h
    l er0,0f480h
    l er2,0f482h
endm

to_binary macro
    mov r4,r0
    mov r5,#0
    add er4,er4
    l er6,bin0[er4]
    mov r4,r1
    mov r5,#0
    add er4,er4
    l er0,bin1[er4]
    add er6,er0
    mov r4,r2
    mov r5,#0
    add er4,er4
    l er0,bin2[er4]
    add er0,er6
endm

cseg #0 at 100h
probe_start:
    di
    mov r0,#081h
    st r0,FCON
    mov r0,#6
    st r0,0f402h
    mov r0,#0a0h
    st r0,0f400h
    mov r0,#0a1h
    st r0,0f400h
    mov r8,#2
    mov r9,#0
    st r8,0f404h
    begin_loop 1,091h
    lea offset pairs
binary_mul:
    l er0,[ea+]
    mul er0,r1
    st er0,[er10]
    next_item binary_mul,2

    begin_loop 2,095h
    lea offset decimal_pairs
pre_mul:
    l er0,[ea+]
    l xr4,[ea+]
    mul_bcd
    st er0,[er10]
    st er2,2[er10]
    next_item pre_mul,4

    begin_loop 3,099h
    mov er14,#0
converted_mul:
    l er2,pairs[er14]
    add er14,#2
    mov r0,r2
    mov r1,#0
    add er0,er0
    l er0,decimal_left[er0]
    mov r2,r3
    mov r3,#0
    add er2,er2
    add er2,er2
    lea offset decimal_right[er2]
    l xr4,[ea]
    mul_bcd
    to_binary
    st er0,[er10]
    next_item converted_mul,2

    begin_loop 4,09dh
    mov er8,#0
binary_div:
    l er0,masses[er8]
    mov r2,r1
    mov r1,r0
    mov r0,#0
    mov r3,#0
    sllc r3,#7
    sllc r2,#7
    sll r1,#7
    lea offset half
    l xr4,[ea]
    add er4,er0
    addc r6,r2
    addc r7,r3
    push xr4
    lea offset divisor
    l xr0,[ea]
    push xr0
    bl __uldivu8lw
    add sp,#4
    pop xr0
    st er0,[er10]
    add er8,#2
    next_item binary_div,2

    mov r8,#4
    mov r9,#0
    st r8,0f404h
    begin_loop 5,0a1h
    mov er14,#0
pre_div:
    lea offset decimal_numerators[er14]
    add er14,#8
    l qr0,[ea]
    lea 0f480h
    st qr0,[ea]
    div_bcd
    st er0,[er10]
    st er2,2[er10]
    next_item pre_div,4

    begin_loop 6,0a5h
    mov er14,#0
converted_div:
    l er0,masses[er14]
    add er14,#2
    mov r2,r1
    mov r3,#0
    add er2,er2
    add er2,er2
    add er2,er2
    mov r1,#0
    add er0,er0
    add er0,er0
    lea offset decimal_low[er0]
    l xr4,[ea]
    lea 0f4a0h
    st xr4,[ea]
    mov er4,#0
    st er4,0f4a4h
    lea offset decimal_high[er2]
    l qr0,[ea]
    lea 0f480h
    st qr0,[ea]
    mov r4,#014h
    st r4,0f400h
    div_bcd
    to_binary
    st er0,[er10]
    next_item converted_div,2

    begin_loop 7,0a9h
    mov er14,#0
binary_x4:
    lea offset binary_blocks[er14]
    add er14,#8
    l qr0,[ea]
    mov r8,r1
    mul er0,r8
    mul er2,r8
    mul er4,r8
    mul er6,r8
    lea [er10]
    st qr0,[ea]
    next_item binary_x4,8

    begin_loop 8,0b1h
    mov er14,#0
    mov r13,#2
    st r13,0f404h
decimal_x4:
    lea offset decimal_blocks[er14]
    add er14,#14
    l er0,[ea+]
    st er0,0f480h
    l qr0,[ea+]
    st er0,0f4a0h
    st er2,0f4a2h
    st er4,0f4a4h
    st er6,0f4a6h
    l xr0,[ea]
    st er0,0f4a8h
    st er2,0f4aah
    st r13,0f405h
    mov r8,#0
    st r8,0f400h
    lea 0f4a0h
    l qr0,[ea+]
    l er8,[ea]
    lea [er10]
    st qr0,[ea+]
    st er8,[ea]
    next_item decimal_x4,10

    mov r0,#0ffh
    st r0,09000h
done:
    b done

probe_data segment table 2h #0h
rseg probe_data
VECTOR_DATA
end
