: u32-arr! ( arr idx val -- ) -rot 4 * + l! ;
create buf 64 allot  buf 64 0 fill
0 buf 2 $deadbeef u32-arr!
." offset-8=" buf 8 + l@ hex . cr
." offset-0=" buf @ hex . cr
." expect deadbeef at offset 8, 0 at offset 0" cr
