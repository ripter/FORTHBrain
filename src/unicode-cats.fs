\ FORTHBrain Experiment 007B — Pure-Forth Unicode Category Table & UTF-8 Decoder
\ Generated from standard Unicode Character Database (General Categories N*, L*,
\ White_Space, and Assigned != Cn) for exact SmolLM2 GPT-2 pre-tokenization.
\ Each 32-bit packed entry stores: (start_codepoint << 4) | flags_4bit.
\ Zero external regex or Unicode library dependencies.

1 constant UC-NUM
2 constant UC-LET
4 constant UC-WS
8 constant UC-DEF

2133 constant UC-NRANGES
Create uc-ranges
  $0000008 l, $000009c l, $00000e8 l, $000020c l, $0000218 l, $0000309 l, $00003a8 l, $000041a l,
  $00005b8 l, $000061a l, $00007b8 l, $000085c l, $0000868 l, $0000a0c l, $0000a18 l, $0000aaa l,
  $0000ab8 l, $0000b29 l, $0000b48 l, $0000b5a l, $0000b68 l, $0000b99 l, $0000baa l, $0000bb8 l,
  $0000bc9 l, $0000bf8 l, $0000c0a l, $0000d78 l, $0000d8a l, $0000f78 l, $0000f8a l, $0002c28 l,
  $0002c6a l, $0002d28 l, $0002e0a l, $0002e58 l, $0002eca l, $0002ed8 l, $0002eea l, $0002ef8 l,
  $000370a l, $0003758 l, $000376a l, $0003780 l, $00037aa l, $00037e8 l, $00037fa l, $0003800 l,
  $0003848 l, $000386a l, $0003878 l, $000388a l, $00038b0 l, $00038ca l, $00038d0 l, $00038ea l,
  $0003a20 l, $0003a3a l, $0003f68 l, $0003f7a l, $0004828 l, $00048aa l, $0005300 l, $000531a l,
  $0005570 l, $000559a l, $00055a8 l, $000560a l, $0005898 l, $00058b0 l, $00058d8 l, $0005900 l,
  $0005918 l, $0005c80 l, $0005d0a l, $0005eb0 l, $0005efa l, $0005f38 l, $0005f50 l, $0006008 l,
  $000620a l, $00064b8 l, $0006609 l, $00066a8 l, $00066ea l, $0006708 l, $000671a l, $0006d48 l,
  $0006d5a l, $0006d68 l, $0006e5a l, $0006e78 l, $0006eea l, $0006f09 l, $0006faa l, $0006fd8 l,
  $0006ffa l, $0007008 l, $00070e0 l, $00070f8 l, $000710a l, $0007118 l, $000712a l, $0007308 l,
  $00074b0 l, $00074da l, $0007a68 l, $0007b1a l, $0007b20 l, $0007c09 l, $0007caa l, $0007eb8 l,
  $0007f4a l, $0007f68 l, $0007faa l, $0007fb0 l, $0007fd8 l, $000800a l, $0008168 l, $00081aa l,
  $00081b8 l, $000824a l, $0008258 l, $000828a l, $0008298 l, $00082e0 l, $0008308 l, $00083f0 l,
  $000840a l, $0008598 l, $00085c0 l, $00085e8 l, $00085f0 l, $000860a l, $00086b0 l, $000870a l,
  $0008888 l, $000889a l, $00088f0 l, $0008908 l, $0008920 l, $0008978 l, $0008a0a l, $0008ca8 l,
  $000904a l, $00093a8 l, $00093da l, $00093e8 l, $000950a l, $0009518 l, $000958a l, $0009628 l,
  $0009669 l, $0009708 l, $000971a l, $0009818 l, $0009840 l, $000985a l, $00098d0 l, $00098fa l,
  $0009910 l, $000993a l, $0009a90 l, $0009aaa l, $0009b10 l, $0009b2a l, $0009b30 l, $0009b6a l,
  $0009ba0 l, $0009bc8 l, $0009bda l, $0009be8 l, $0009c50 l, $0009c78 l, $0009c90 l, $0009cb8 l,
  $0009cea l, $0009cf0 l, $0009d78 l, $0009d80 l, $0009dca l, $0009de0 l, $0009dfa l, $0009e28 l,
  $0009e40 l, $0009e69 l, $0009f0a l, $0009f28 l, $0009f49 l, $0009fa8 l, $0009fca l, $0009fd8 l,
  $0009ff0 l, $000a018 l, $000a040 l, $000a05a l, $000a0b0 l, $000a0fa l, $000a110 l, $000a13a l,
  $000a290 l, $000a2aa l, $000a310 l, $000a32a l, $000a340 l, $000a35a l, $000a370 l, $000a38a l,
  $000a3a0 l, $000a3c8 l, $000a3d0 l, $000a3e8 l, $000a430 l, $000a478 l, $000a490 l, $000a4b8 l,
  $000a4e0 l, $000a518 l, $000a520 l, $000a59a l, $000a5d0 l, $000a5ea l, $000a5f0 l, $000a669 l,
  $000a708 l, $000a72a l, $000a758 l, $000a770 l, $000a818 l, $000a840 l, $000a85a l, $000a8e0 l,
  $000a8fa l, $000a920 l, $000a93a l, $000aa90 l, $000aaaa l, $000ab10 l, $000ab2a l, $000ab40 l,
  $000ab5a l, $000aba0 l, $000abc8 l, $000abda l, $000abe8 l, $000ac60 l, $000ac78 l, $000aca0 l,
  $000acb8 l, $000ace0 l, $000ad0a l, $000ad10 l, $000ae0a l, $000ae28 l, $000ae40 l, $000ae69 l,
  $000af08 l, $000af20 l, $000af9a l, $000afa8 l, $000b000 l, $000b018 l, $000b040 l, $000b05a l,
  $000b0d0 l, $000b0fa l, $000b110 l, $000b13a l, $000b290 l, $000b2aa l, $000b310 l, $000b32a l,
  $000b340 l, $000b35a l, $000b3a0 l, $000b3c8 l, $000b3da l, $000b3e8 l, $000b450 l, $000b478 l,
  $000b490 l, $000b4b8 l, $000b4e0 l, $000b558 l, $000b580 l, $000b5ca l, $000b5e0 l, $000b5fa l,
  $000b628 l, $000b640 l, $000b669 l, $000b708 l, $000b71a l, $000b729 l, $000b780 l, $000b828 l,
  $000b83a l, $000b840 l, $000b85a l, $000b8b0 l, $000b8ea l, $000b910 l, $000b92a l, $000b960 l,
  $000b99a l, $000b9b0 l, $000b9ca l, $000b9d0 l, $000b9ea l, $000ba00 l, $000ba3a l, $000ba50 l,
  $000ba8a l, $000bab0 l, $000baea l, $000bba0 l, $000bbe8 l, $000bc30 l, $000bc68 l, $000bc90 l,
  $000bca8 l, $000bce0 l, $000bd0a l, $000bd10 l, $000bd78 l, $000bd80 l, $000be69 l, $000bf38 l,
  $000bfb0 l, $000c008 l, $000c05a l, $000c0d0 l, $000c0ea l, $000c110 l, $000c12a l, $000c290 l,
  $000c2aa l, $000c3a0 l, $000c3c8 l, $000c3da l, $000c3e8 l, $000c450 l, $000c468 l, $000c490 l,
  $000c4a8 l, $000c4e0 l, $000c558 l, $000c570 l, $000c58a l, $000c5b0 l, $000c5da l, $000c5e0 l,
  $000c60a l, $000c628 l, $000c640 l, $000c669 l, $000c700 l, $000c778 l, $000c789 l, $000c7f8 l,
  $000c80a l, $000c818 l, $000c85a l, $000c8d0 l, $000c8ea l, $000c910 l, $000c92a l, $000ca90 l,
  $000caaa l, $000cb40 l, $000cb5a l, $000cba0 l, $000cbc8 l, $000cbda l, $000cbe8 l, $000cc50 l,
  $000cc68 l, $000cc90 l, $000cca8 l, $000cce0 l, $000cd58 l, $000cd70 l, $000cdda l, $000cdf0 l,
  $000ce0a l, $000ce28 l, $000ce40 l, $000ce69 l, $000cf00 l, $000cf1a l, $000cf38 l, $000cf40 l,
  $000d008 l, $000d04a l, $000d0d0 l, $000d0ea l, $000d110 l, $000d12a l, $000d3b8 l, $000d3da l,
  $000d3e8 l, $000d450 l, $000d468 l, $000d490 l, $000d4a8 l, $000d4ea l, $000d4f8 l, $000d500 l,
  $000d54a l, $000d578 l, $000d589 l, $000d5fa l, $000d628 l, $000d640 l, $000d669 l, $000d798 l,
  $000d7aa l, $000d800 l, $000d818 l, $000d840 l, $000d85a l, $000d970 l, $000d9aa l, $000db20 l,
  $000db3a l, $000dbc0 l, $000dbda l, $000dbe0 l, $000dc0a l, $000dc70 l, $000dca8 l, $000dcb0 l,
  $000dcf8 l, $000dd50 l, $000dd68 l, $000dd70 l, $000dd88 l, $000de00 l, $000de69 l, $000df00 l,
  $000df28 l, $000df50 l, $000e01a l, $000e318 l, $000e32a l, $000e348 l, $000e3b0 l, $000e3f8 l,
  $000e40a l, $000e478 l, $000e509 l, $000e5a8 l, $000e5c0 l, $000e81a l, $000e830 l, $000e84a l,
  $000e850 l, $000e86a l, $000e8b0 l, $000e8ca l, $000ea40 l, $000ea5a l, $000ea60 l, $000ea7a l,
  $000eb18 l, $000eb2a l, $000eb48 l, $000ebda l, $000ebe0 l, $000ec0a l, $000ec50 l, $000ec6a l,
  $000ec70 l, $000ec88 l, $000ecf0 l, $000ed09 l, $000eda0 l, $000edca l, $000ee00 l, $000f00a l,
  $000f018 l, $000f209 l, $000f348 l, $000f40a l, $000f480 l, $000f49a l, $000f6d0 l, $000f718 l,
  $000f88a l, $000f8d8 l, $000f980 l, $000f998 l, $000fbd0 l, $000fbe8 l, $000fcd0 l, $000fce8 l,
  $000fdb0 l, $001000a l, $00102b8 l, $00103fa l, $0010409 l, $00104a8 l, $001050a l, $0010568 l,
  $00105aa l, $00105e8 l, $001061a l, $0010628 l, $001065a l, $0010678 l, $00106ea l, $0010718 l,
  $001075a l, $0010828 l, $00108ea l, $00108f8 l, $0010909 l, $00109a8 l, $0010a0a l, $0010c60 l,
  $0010c7a l, $0010c80 l, $0010cda l, $0010ce0 l, $0010d0a l, $0010fb8 l, $0010fca l, $0012490 l,
  $00124aa l, $00124e0 l, $001250a l, $0012570 l, $001258a l, $0012590 l, $00125aa l, $00125e0 l,
  $001260a l, $0012890 l, $00128aa l, $00128e0 l, $001290a l, $0012b10 l, $0012b2a l, $0012b60 l,
  $0012b8a l, $0012bf0 l, $0012c0a l, $0012c10 l, $0012c2a l, $0012c60 l, $0012c8a l, $0012d70 l,
  $0012d8a l, $0013110 l, $001312a l, $0013160 l, $001318a l, $00135b0 l, $00135d8 l, $0013699 l,
  $00137d0 l, $001380a l, $0013908 l, $00139a0 l, $0013a0a l, $0013f60 l, $0013f8a l, $0013fe0 l,
  $0014008 l, $001401a l, $00166d8 l, $00166fa l, $001680c l, $001681a l, $00169b8 l, $00169d0 l,
  $0016a0a l, $0016eb8 l, $0016ee9 l, $0016f1a l, $0016f90 l, $001700a l, $0017128 l, $0017160 l,
  $00171fa l, $0017328 l, $0017370 l, $001740a l, $0017528 l, $0017540 l, $001760a l, $00176d0 l,
  $00176ea l, $0017710 l, $0017728 l, $0017740 l, $001780a l, $0017b48 l, $0017d7a l, $0017d88 l,
  $0017dca l, $0017dd8 l, $0017de0 l, $0017e09 l, $0017ea0 l, $0017f09 l, $0017fa0 l, $0018008 l,
  $0018109 l, $00181a0 l, $001820a l, $0018790 l, $001880a l, $0018858 l, $001887a l, $0018a98 l,
  $0018aaa l, $0018ab0 l, $0018b0a l, $0018f60 l, $001900a l, $00191f0 l, $0019208 l, $00192c0 l,
  $0019308 l, $00193c0 l, $0019408 l, $0019410 l, $0019448 l, $0019469 l, $001950a l, $00196e0 l,
  $001970a l, $0019750 l, $001980a l, $0019ac0 l, $0019b0a l, $0019ca0 l, $0019d09 l, $0019db0 l,
  $0019de8 l, $001a00a l, $001a178 l, $001a1c0 l, $001a1e8 l, $001a20a l, $001a558 l, $001a5f0 l,
  $001a608 l, $001a7d0 l, $001a7f8 l, $001a809 l, $001a8a0 l, $001a909 l, $001a9a0 l, $001aa08 l,
  $001aa7a l, $001aa88 l, $001aae0 l, $001ab08 l, $001acf0 l, $001b008 l, $001b05a l, $001b348 l,
  $001b45a l, $001b4d0 l, $001b4e8 l, $001b509 l, $001b5a8 l, $001b83a l, $001ba18 l, $001baea l,
  $001bb09 l, $001bbaa l, $001be68 l, $001bf40 l, $001bfc8 l, $001c00a l, $001c248 l, $001c380 l,
  $001c3b8 l, $001c409 l, $001c4a0 l, $001c4da l, $001c509 l, $001c5aa l, $001c7e8 l, $001c80a l,
  $001c8b0 l, $001c90a l, $001cbb0 l, $001cbda l, $001cc08 l, $001cc80 l, $001cd08 l, $001ce9a l,
  $001ced8 l, $001ceea l, $001cf48 l, $001cf5a l, $001cf78 l, $001cfaa l, $001cfb0 l, $001d00a l,
  $001dc08 l, $001e00a l, $001f160 l, $001f18a l, $001f1e0 l, $001f20a l, $001f460 l, $001f48a l,
  $001f4e0 l, $001f50a l, $001f580 l, $001f59a l, $001f5a0 l, $001f5ba l, $001f5c0 l, $001f5da l,
  $001f5e0 l, $001f5fa l, $001f7e0 l, $001f80a l, $001fb50 l, $001fb6a l, $001fbd8 l, $001fbea l,
  $001fbf8 l, $001fc2a l, $001fc50 l, $001fc6a l, $001fcd8 l, $001fd0a l, $001fd40 l, $001fd6a l,
  $001fdc0 l, $001fdd8 l, $001fe0a l, $001fed8 l, $001ff00 l, $001ff2a l, $001ff50 l, $001ff6a l,
  $001ffd8 l, $001fff0 l, $002000c l, $00200b8 l, $002028c l, $00202a8 l, $00202fc l, $0020308 l,
  $00205fc l, $0020608 l, $0020650 l, $0020668 l, $0020709 l, $002071a l, $0020720 l, $0020749 l,
  $00207a8 l, $00207fa l, $0020809 l, $00208a8 l, $00208f0 l, $002090a l, $00209d0 l, $0020a08 l,
  $0020c10 l, $0020d08 l, $0020f10 l, $0021008 l, $002102a l, $0021038 l, $002107a l, $0021088 l,
  $00210aa l, $0021148 l, $002115a l, $0021168 l, $002119a l, $00211e8 l, $002124a l, $0021258 l,
  $002126a l, $0021278 l, $002128a l, $0021298 l, $00212aa l, $00212e8 l, $00212fa l, $00213a8 l,
  $00213ca l, $0021408 l, $002145a l, $00214a8 l, $00214ea l, $00214f8 l, $0021509 l, $002183a l,
  $0021859 l, $00218a8 l, $00218c0 l, $0021908 l, $00242a0 l, $0024408 l, $00244b0 l, $0024609 l,
  $00249c8 l, $0024ea9 l, $0025008 l, $0027769 l, $0027948 l, $002b740 l, $002b768 l, $002b960 l,
  $002b978 l, $002c00a l, $002ce58 l, $002ceba l, $002cef8 l, $002cf2a l, $002cf40 l, $002cf98 l,
  $002cfd9 l, $002cfe8 l, $002d00a l, $002d260 l, $002d27a l, $002d280 l, $002d2da l, $002d2e0 l,
  $002d30a l, $002d680 l, $002d6fa l, $002d708 l, $002d710 l, $002d7f8 l, $002d80a l, $002d970 l,
  $002da0a l, $002da70 l, $002da8a l, $002daf0 l, $002db0a l, $002db70 l, $002db8a l, $002dbf0 l,
  $002dc0a l, $002dc70 l, $002dc8a l, $002dcf0 l, $002dd0a l, $002dd70 l, $002dd8a l, $002ddf0 l,
  $002de08 l, $002e2fa l, $002e308 l, $002e5e0 l, $002e808 l, $002e9a0 l, $002e9b8 l, $002ef40 l,
  $002f008 l, $002fd60 l, $002ff08 l, $003000c l, $0030018 l, $003005a l, $0030079 l, $0030088 l,
  $0030219 l, $00302a8 l, $003031a l, $0030368 l, $0030389 l, $00303ba l, $00303d8 l, $0030400 l,
  $003041a l, $0030970 l, $0030998 l, $00309da l, $0030a08 l, $0030a1a l, $0030fb8 l, $0030fca l,
  $0031000 l, $003105a l, $0031300 l, $003131a l, $00318f0 l, $0031908 l, $0031929 l, $0031968 l,
  $0031a0a l, $0031c08 l, $0031e60 l, $0031ef8 l, $0031f0a l, $0032008 l, $00321f0 l, $0032209 l,
  $00322a8 l, $0032489 l, $0032508 l, $0032519 l, $0032608 l, $0032809 l, $00328a8 l, $0032b19 l,
  $0032c08 l, $003400a l, $004dc08 l, $004e00a l, $00a48d0 l, $00a4908 l, $00a4c70 l, $00a4d0a l,
  $00a4fe8 l, $00a500a l, $00a60d8 l, $00a610a l, $00a6209 l, $00a62aa l, $00a62c0 l, $00a640a l,
  $00a66f8 l, $00a67fa l, $00a69e8 l, $00a6a0a l, $00a6e69 l, $00a6f08 l, $00a6f80 l, $00a7008 l,
  $00a717a l, $00a7208 l, $00a722a l, $00a7898 l, $00a78ba l, $00a7ce0 l, $00a7d0a l, $00a7d20 l,
  $00a7d3a l, $00a7d40 l, $00a7d5a l, $00a7dd0 l, $00a7f2a l, $00a8028 l, $00a803a l, $00a8068 l,
  $00a807a l, $00a80b8 l, $00a80ca l, $00a8238 l, $00a82d0 l, $00a8309 l, $00a8368 l, $00a83a0 l,
  $00a840a l, $00a8748 l, $00a8780 l, $00a8808 l, $00a882a l, $00a8b48 l, $00a8c60 l, $00a8ce8 l,
  $00a8d09 l, $00a8da0 l, $00a8e08 l, $00a8f2a l, $00a8f88 l, $00a8fba l, $00a8fc8 l, $00a8fda l,
  $00a8ff8 l, $00a9009 l, $00a90aa l, $00a9268 l, $00a930a l, $00a9478 l, $00a9540 l, $00a95f8 l,
  $00a960a l, $00a97d0 l, $00a9808 l, $00a984a l, $00a9b38 l, $00a9ce0 l, $00a9cfa l, $00a9d09 l,
  $00a9da0 l, $00a9de8 l, $00a9e0a l, $00a9e58 l, $00a9e6a l, $00a9f09 l, $00a9faa l, $00a9ff0 l,
  $00aa00a l, $00aa298 l, $00aa370 l, $00aa40a l, $00aa438 l, $00aa44a l, $00aa4c8 l, $00aa4e0 l,
  $00aa509 l, $00aa5a0 l, $00aa5c8 l, $00aa60a l, $00aa778 l, $00aa7aa l, $00aa7b8 l, $00aa7ea l,
  $00aab08 l, $00aab1a l, $00aab28 l, $00aab5a l, $00aab78 l, $00aab9a l, $00aabe8 l, $00aac0a l,
  $00aac18 l, $00aac2a l, $00aac30 l, $00aadba l, $00aade8 l, $00aae0a l, $00aaeb8 l, $00aaf2a l,
  $00aaf58 l, $00aaf70 l, $00ab01a l, $00ab070 l, $00ab09a l, $00ab0f0 l, $00ab11a l, $00ab170 l,
  $00ab20a l, $00ab270 l, $00ab28a l, $00ab2f0 l, $00ab30a l, $00ab5b8 l, $00ab5ca l, $00ab6a8 l,
  $00ab6c0 l, $00ab70a l, $00abe38 l, $00abee0 l, $00abf09 l, $00abfa0 l, $00ac00a l, $00d7a40 l,
  $00d7b0a l, $00d7c70 l, $00d7cba l, $00d7fc0 l, $00d8008 l, $00f900a l, $00fa6e0 l, $00fa70a l,
  $00fada0 l, $00fb00a l, $00fb070 l, $00fb13a l, $00fb180 l, $00fb1da l, $00fb1e8 l, $00fb1fa l,
  $00fb298 l, $00fb2aa l, $00fb370 l, $00fb38a l, $00fb3d0 l, $00fb3ea l, $00fb3f0 l, $00fb40a l,
  $00fb420 l, $00fb43a l, $00fb450 l, $00fb46a l, $00fbb28 l, $00fbc30 l, $00fbd3a l, $00fd3e8 l,
  $00fd50a l, $00fd900 l, $00fd92a l, $00fdc80 l, $00fdcf8 l, $00fdd00 l, $00fdf0a l, $00fdfc8 l,
  $00fe1a0 l, $00fe208 l, $00fe530 l, $00fe548 l, $00fe670 l, $00fe688 l, $00fe6c0 l, $00fe70a l,
  $00fe750 l, $00fe76a l, $00fefd0 l, $00feff8 l, $00ff000 l, $00ff018 l, $00ff109 l, $00ff1a8 l,
  $00ff21a l, $00ff3b8 l, $00ff41a l, $00ff5b8 l, $00ff66a l, $00ffbf0 l, $00ffc2a l, $00ffc80 l,
  $00ffcaa l, $00ffd00 l, $00ffd2a l, $00ffd80 l, $00ffdaa l, $00ffdd0 l, $00ffe08 l, $00ffe70 l,
  $00ffe88 l, $00ffef0 l, $00fff98 l, $00fffe0 l, $010000a l, $01000c0 l, $01000da l, $0100270 l,
  $010028a l, $01003b0 l, $01003ca l, $01003e0 l, $01003fa l, $01004e0 l, $010050a l, $01005e0 l,
  $010080a l, $0100fb0 l, $0101008 l, $0101030 l, $0101079 l, $0101340 l, $0101378 l, $0101409 l,
  $0101798 l, $01018a9 l, $01018c8 l, $01018f0 l, $0101908 l, $01019d0 l, $0101a08 l, $0101a10 l,
  $0101d08 l, $0101fe0 l, $010280a l, $01029d0 l, $0102a0a l, $0102d10 l, $0102e08 l, $0102e19 l,
  $0102fc0 l, $010300a l, $0103209 l, $0103240 l, $01032da l, $0103419 l, $010342a l, $01034a9 l,
  $01034b0 l, $010350a l, $0103768 l, $01037b0 l, $010380a l, $01039e0 l, $01039f8 l, $0103a0a l,
  $0103c40 l, $0103c8a l, $0103d08 l, $0103d19 l, $0103d60 l, $010400a l, $01049e0 l, $0104a09 l,
  $0104aa0 l, $0104b0a l, $0104d40 l, $0104d8a l, $0104fc0 l, $010500a l, $0105280 l, $010530a l,
  $0105640 l, $01056f8 l, $010570a l, $01057b0 l, $01057ca l, $01058b0 l, $01058ca l, $0105930 l,
  $010594a l, $0105960 l, $010597a l, $0105a20 l, $0105a3a l, $0105b20 l, $0105b3a l, $0105ba0 l,
  $0105bba l, $0105bd0 l, $0105c0a l, $0105f40 l, $010600a l, $0107370 l, $010740a l, $0107560 l,
  $010760a l, $0107680 l, $010780a l, $0107860 l, $010787a l, $0107b10 l, $0107b2a l, $0107bb0 l,
  $010800a l, $0108060 l, $010808a l, $0108090 l, $01080aa l, $0108360 l, $010837a l, $0108390 l,
  $01083ca l, $01083d0 l, $01083fa l, $0108560 l, $0108578 l, $0108589 l, $010860a l, $0108778 l,
  $0108799 l, $010880a l, $01089f0 l, $0108a79 l, $0108b00 l, $0108e0a l, $0108f30 l, $0108f4a l,
  $0108f60 l, $0108fb9 l, $010900a l, $0109169 l, $01091c0 l, $01091f8 l, $010920a l, $01093a0 l,
  $01093f8 l, $0109400 l, $010980a l, $0109b80 l, $0109bc9 l, $0109bea l, $0109c09 l, $0109d00 l,
  $0109d29 l, $010a00a l, $010a018 l, $010a040 l, $010a058 l, $010a070 l, $010a0c8 l, $010a10a l,
  $010a140 l, $010a15a l, $010a180 l, $010a19a l, $010a360 l, $010a388 l, $010a3b0 l, $010a3f8 l,
  $010a409 l, $010a490 l, $010a508 l, $010a590 l, $010a60a l, $010a7d9 l, $010a7f8 l, $010a80a l,
  $010a9d9 l, $010aa00 l, $010ac0a l, $010ac88 l, $010ac9a l, $010ae58 l, $010ae70 l, $010aeb9 l,
  $010af08 l, $010af70 l, $010b00a l, $010b360 l, $010b398 l, $010b40a l, $010b560 l, $010b589 l,
  $010b60a l, $010b730 l, $010b789 l, $010b80a l, $010b920 l, $010b998 l, $010b9d0 l, $010ba99 l,
  $010bb00 l, $010c00a l, $010c490 l, $010c80a l, $010cb30 l, $010cc0a l, $010cf30 l, $010cfa9 l,
  $010d00a l, $010d248 l, $010d280 l, $010d309 l, $010d3a0 l, $010d409 l, $010d4aa l, $010d660 l,
  $010d698 l, $010d6fa l, $010d860 l, $010d8e8 l, $010d900 l, $010e609 l, $010e7f0 l, $010e80a l,
  $010eaa0 l, $010eab8 l, $010eae0 l, $010eb0a l, $010eb20 l, $010ec2a l, $010ec50 l, $010efc8 l,
  $010f00a l, $010f1d9 l, $010f27a l, $010f280 l, $010f30a l, $010f468 l, $010f519 l, $010f558 l,
  $010f5a0 l, $010f70a l, $010f828 l, $010f8a0 l, $010fb0a l, $010fc59 l, $010fcc0 l, $010fe0a l,
  $010ff70 l, $0110008 l, $011003a l, $0110388 l, $01104e0 l, $0110529 l, $0110708 l, $011071a l,
  $0110738 l, $011075a l, $0110760 l, $01107f8 l, $011083a l, $0110b08 l, $0110c30 l, $0110cd8 l,
  $0110ce0 l, $0110d0a l, $0110e90 l, $0110f09 l, $0110fa0 l, $0111008 l, $011103a l, $0111278 l,
  $0111350 l, $0111369 l, $0111408 l, $011144a l, $0111458 l, $011147a l, $0111480 l, $011150a l,
  $0111738 l, $011176a l, $0111770 l, $0111808 l, $011183a l, $0111b38 l, $0111c1a l, $0111c58 l,
  $0111d09 l, $0111daa l, $0111db8 l, $0111dca l, $0111dd8 l, $0111e00 l, $0111e19 l, $0111f50 l,
  $011200a l, $0112120 l, $011213a l, $01122c8 l, $01123fa l, $0112418 l, $0112420 l, $011280a l,
  $0112870 l, $011288a l, $0112890 l, $01128aa l, $01128e0 l, $01128fa l, $01129e0 l, $01129fa l,
  $0112a98 l, $0112aa0 l, $0112b0a l, $0112df8 l, $0112eb0 l, $0112f09 l, $0112fa0 l, $0113008 l,
  $0113040 l, $011305a l, $01130d0 l, $01130fa l, $0113110 l, $011313a l, $0113290 l, $01132aa l,
  $0113310 l, $011332a l, $0113340 l, $011335a l, $01133a0 l, $01133b8 l, $01133da l, $01133e8 l,
  $0113450 l, $0113478 l, $0113490 l, $01134b8 l, $01134e0 l, $011350a l, $0113510 l, $0113578 l,
  $0113580 l, $01135da l, $0113628 l, $0113640 l, $0113668 l, $01136d0 l, $0113708 l, $0113750 l,
  $011380a l, $01138a0 l, $01138ba l, $01138c0 l, $01138ea l, $01138f0 l, $011390a l, $0113b60 l,
  $0113b7a l, $0113b88 l, $0113c10 l, $0113c28 l, $0113c30 l, $0113c58 l, $0113c60 l, $0113c78 l,
  $0113cb0 l, $0113cc8 l, $0113d1a l, $0113d28 l, $0113d3a l, $0113d48 l, $0113d60 l, $0113d78 l,
  $0113d90 l, $0113e18 l, $0113e30 l, $011400a l, $0114358 l, $011447a l, $01144b8 l, $0114509 l,
  $01145a8 l, $01145c0 l, $01145d8 l, $01145fa l, $0114620 l, $011480a l, $0114b08 l, $0114c4a l,
  $0114c68 l, $0114c7a l, $0114c80 l, $0114d09 l, $0114da0 l, $011580a l, $0115af8 l, $0115b60 l,
  $0115b88 l, $0115d8a l, $0115dc8 l, $0115de0 l, $011600a l, $0116308 l, $011644a l, $0116450 l,
  $0116509 l, $01165a0 l, $0116608 l, $01166d0 l, $011680a l, $0116ab8 l, $0116b8a l, $0116b98 l,
  $0116ba0 l, $0116c09 l, $0116ca0 l, $0116d09 l, $0116e40 l, $011700a l, $01171b0 l, $01171d8 l,
  $01172c0 l, $0117309 l, $01173c8 l, $011740a l, $0117470 l, $011800a l, $01182c8 l, $01183c0 l,
  $0118a0a l, $0118e09 l, $0118f30 l, $0118ffa l, $0119070 l, $011909a l, $01190a0 l, $01190ca l,
  $0119140 l, $011915a l, $0119170 l, $011918a l, $0119308 l, $0119360 l, $0119378 l, $0119390 l,
  $01193b8 l, $01193fa l, $0119408 l, $011941a l, $0119428 l, $0119470 l, $0119509 l, $01195a0 l,
  $0119a0a l, $0119a80 l, $0119aaa l, $0119d18 l, $0119d80 l, $0119da8 l, $0119e1a l, $0119e28 l,
  $0119e3a l, $0119e48 l, $0119e50 l, $011a00a l, $011a018 l, $011a0ba l, $011a338 l, $011a3aa l,
  $011a3b8 l, $011a480 l, $011a50a l, $011a518 l, $011a5ca l, $011a8a8 l, $011a9da l, $011a9e8 l,
  $011aa30 l, $011ab0a l, $011af90 l, $011b008 l, $011b0a0 l, $011bc0a l, $011be18 l, $011be20 l,
  $011bf09 l, $011bfa0 l, $011c00a l, $011c090 l, $011c0aa l, $011c2f8 l, $011c370 l, $011c388 l,
  $011c40a l, $011c418 l, $011c460 l, $011c509 l, $011c6d0 l, $011c708 l, $011c72a l, $011c900 l,
  $011c928 l, $011ca80 l, $011ca98 l, $011cb70 l, $011d00a l, $011d070 l, $011d08a l, $011d0a0 l,
  $011d0ba l, $011d318 l, $011d370 l, $011d3a8 l, $011d3b0 l, $011d3c8 l, $011d3e0 l, $011d3f8 l,
  $011d46a l, $011d478 l, $011d480 l, $011d509 l, $011d5a0 l, $011d60a l, $011d660 l, $011d67a l,
  $011d690 l, $011d6aa l, $011d8a8 l, $011d8f0 l, $011d908 l, $011d920 l, $011d938 l, $011d98a l,
  $011d990 l, $011da09 l, $011daa0 l, $011ee0a l, $011ef38 l, $011ef90 l, $011f008 l, $011f02a l,
  $011f038 l, $011f04a l, $011f110 l, $011f12a l, $011f348 l, $011f3b0 l, $011f3e8 l, $011f509 l,
  $011f5a8 l, $011f5b0 l, $011fb0a l, $011fb10 l, $011fc09 l, $011fd58 l, $011ff20 l, $011fff8 l,
  $012000a l, $01239a0 l, $0124009 l, $01246f0 l, $0124708 l, $0124750 l, $012480a l, $0125440 l,
  $012f90a l, $012ff18 l, $012ff30 l, $013000a l, $0134308 l, $013441a l, $0134478 l, $0134560 l,
  $013460a l, $0143fb0 l, $014400a l, $0146470 l, $016100a l, $01611e8 l, $0161309 l, $01613a0 l,
  $016800a l, $016a390 l, $016a40a l, $016a5f0 l, $016a609 l, $016a6a0 l, $016a6e8 l, $016a70a l,
  $016abf0 l, $016ac09 l, $016aca0 l, $016ad0a l, $016aee0 l, $016af08 l, $016af60 l, $016b00a l,
  $016b308 l, $016b40a l, $016b448 l, $016b460 l, $016b509 l, $016b5a0 l, $016b5b9 l, $016b620 l,
  $016b63a l, $016b780 l, $016b7da l, $016b900 l, $016d40a l, $016d6d8 l, $016d709 l, $016d7a0 l,
  $016e40a l, $016e809 l, $016e978 l, $016e9b0 l, $016f00a l, $016f4b0 l, $016f4f8 l, $016f50a l,
  $016f518 l, $016f880 l, $016f8f8 l, $016f93a l, $016fa00 l, $016fe0a l, $016fe28 l, $016fe3a l,
  $016fe48 l, $016fe50 l, $016ff08 l, $016ff20 l, $017000a l, $0187f80 l, $018800a l, $018cd60 l,
  $018cffa l, $018d090 l, $01aff0a l, $01aff40 l, $01aff5a l, $01affc0 l, $01affda l, $01afff0 l,
  $01b000a l, $01b1230 l, $01b132a l, $01b1330 l, $01b150a l, $01b1530 l, $01b155a l, $01b1560 l,
  $01b164a l, $01b1680 l, $01b170a l, $01b2fc0 l, $01bc00a l, $01bc6b0 l, $01bc70a l, $01bc7d0 l,
  $01bc80a l, $01bc890 l, $01bc90a l, $01bc9a0 l, $01bc9c8 l, $01bca40 l, $01cc008 l, $01ccf09 l,
  $01ccfa0 l, $01cd008 l, $01ceb40 l, $01cf008 l, $01cf2e0 l, $01cf308 l, $01cf470 l, $01cf508 l,
  $01cfc40 l, $01d0008 l, $01d0f60 l, $01d1008 l, $01d1270 l, $01d1298 l, $01d1eb0 l, $01d2008 l,
  $01d2460 l, $01d2c09 l, $01d2d40 l, $01d2e09 l, $01d2f40 l, $01d3008 l, $01d3570 l, $01d3609 l,
  $01d3790 l, $01d400a l, $01d4550 l, $01d456a l, $01d49d0 l, $01d49ea l, $01d4a00 l, $01d4a2a l,
  $01d4a30 l, $01d4a5a l, $01d4a70 l, $01d4a9a l, $01d4ad0 l, $01d4aea l, $01d4ba0 l, $01d4bba l,
  $01d4bc0 l, $01d4bda l, $01d4c40 l, $01d4c5a l, $01d5060 l, $01d507a l, $01d50b0 l, $01d50da l,
  $01d5150 l, $01d516a l, $01d51d0 l, $01d51ea l, $01d53a0 l, $01d53ba l, $01d53f0 l, $01d540a l,
  $01d5450 l, $01d546a l, $01d5470 l, $01d54aa l, $01d5510 l, $01d552a l, $01d6a60 l, $01d6a8a l,
  $01d6c18 l, $01d6c2a l, $01d6db8 l, $01d6dca l, $01d6fb8 l, $01d6fca l, $01d7158 l, $01d716a l,
  $01d7358 l, $01d736a l, $01d74f8 l, $01d750a l, $01d76f8 l, $01d770a l, $01d7898 l, $01d78aa l,
  $01d7a98 l, $01d7aaa l, $01d7c38 l, $01d7c4a l, $01d7cc0 l, $01d7ce9 l, $01d8008 l, $01da8c0 l,
  $01da9b8 l, $01daa00 l, $01daa18 l, $01dab00 l, $01df00a l, $01df1f0 l, $01df25a l, $01df2b0 l,
  $01e0008 l, $01e0070 l, $01e0088 l, $01e0190 l, $01e01b8 l, $01e0220 l, $01e0238 l, $01e0250 l,
  $01e0268 l, $01e02b0 l, $01e030a l, $01e06e0 l, $01e08f8 l, $01e0900 l, $01e100a l, $01e12d0 l,
  $01e1308 l, $01e137a l, $01e13e0 l, $01e1409 l, $01e14a0 l, $01e14ea l, $01e14f8 l, $01e1500 l,
  $01e290a l, $01e2ae8 l, $01e2af0 l, $01e2c0a l, $01e2ec8 l, $01e2f09 l, $01e2fa0 l, $01e2ff8 l,
  $01e3000 l, $01e4d0a l, $01e4ec8 l, $01e4f09 l, $01e4fa0 l, $01e5d0a l, $01e5ee8 l, $01e5f0a l,
  $01e5f19 l, $01e5fb0 l, $01e5ff8 l, $01e6000 l, $01e7e0a l, $01e7e70 l, $01e7e8a l, $01e7ec0 l,
  $01e7eda l, $01e7ef0 l, $01e7f0a l, $01e7ff0 l, $01e800a l, $01e8c50 l, $01e8c79 l, $01e8d08 l,
  $01e8d70 l, $01e900a l, $01e9448 l, $01e94ba l, $01e94c0 l, $01e9509 l, $01e95a0 l, $01e95e8 l,
  $01e9600 l, $01ec719 l, $01ecac8 l, $01ecad9 l, $01ecb08 l, $01ecb19 l, $01ecb50 l, $01ed019 l,
  $01ed2e8 l, $01ed2f9 l, $01ed3e0 l, $01ee00a l, $01ee040 l, $01ee05a l, $01ee200 l, $01ee21a l,
  $01ee230 l, $01ee24a l, $01ee250 l, $01ee27a l, $01ee280 l, $01ee29a l, $01ee330 l, $01ee34a l,
  $01ee380 l, $01ee39a l, $01ee3a0 l, $01ee3ba l, $01ee3c0 l, $01ee42a l, $01ee430 l, $01ee47a l,
  $01ee480 l, $01ee49a l, $01ee4a0 l, $01ee4ba l, $01ee4c0 l, $01ee4da l, $01ee500 l, $01ee51a l,
  $01ee530 l, $01ee54a l, $01ee550 l, $01ee57a l, $01ee580 l, $01ee59a l, $01ee5a0 l, $01ee5ba l,
  $01ee5c0 l, $01ee5da l, $01ee5e0 l, $01ee5fa l, $01ee600 l, $01ee61a l, $01ee630 l, $01ee64a l,
  $01ee650 l, $01ee67a l, $01ee6b0 l, $01ee6ca l, $01ee730 l, $01ee74a l, $01ee780 l, $01ee79a l,
  $01ee7d0 l, $01ee7ea l, $01ee7f0 l, $01ee80a l, $01ee8a0 l, $01ee8ba l, $01ee9c0 l, $01eea1a l,
  $01eea40 l, $01eea5a l, $01eeaa0 l, $01eeaba l, $01eebc0 l, $01eef08 l, $01eef20 l, $01f0008 l,
  $01f02c0 l, $01f0308 l, $01f0940 l, $01f0a08 l, $01f0af0 l, $01f0b18 l, $01f0c00 l, $01f0c18 l,
  $01f0d00 l, $01f0d18 l, $01f0f60 l, $01f1009 l, $01f10d8 l, $01f1ae0 l, $01f1e68 l, $01f2030 l,
  $01f2108 l, $01f23c0 l, $01f2408 l, $01f2490 l, $01f2508 l, $01f2520 l, $01f2608 l, $01f2660 l,
  $01f3008 l, $01f6d80 l, $01f6dc8 l, $01f6ed0 l, $01f6f08 l, $01f6fd0 l, $01f7008 l, $01f7770 l,
  $01f77b8 l, $01f7da0 l, $01f7e08 l, $01f7ec0 l, $01f7f08 l, $01f7f10 l, $01f8008 l, $01f80c0 l,
  $01f8108 l, $01f8480 l, $01f8508 l, $01f85a0 l, $01f8608 l, $01f8880 l, $01f8908 l, $01f8ae0 l,
  $01f8b08 l, $01f8bc0 l, $01f8c08 l, $01f8c20 l, $01f9008 l, $01fa540 l, $01fa608 l, $01fa6e0 l,
  $01fa708 l, $01fa7d0 l, $01fa808 l, $01fa8a0 l, $01fa8f8 l, $01fac70 l, $01face8 l, $01fadd0 l,
  $01fadf8 l, $01faea0 l, $01faf08 l, $01faf90 l, $01fb008 l, $01fb930 l, $01fb948 l, $01fbf09 l,
  $01fbfa0 l, $020000a l, $02a6e00 l, $02a700a l, $02b73a0 l, $02b740a l, $02b81e0 l, $02b820a l,
  $02cea20 l, $02ceb0a l, $02ebe10 l, $02ebf0a l, $02ee5e0 l, $02f800a l, $02fa1e0 l, $030000a l,
  $03134b0 l, $031350a l, $0323b00 l, $0e00018 l, $0e00020 l, $0e00208 l, $0e00800 l, $0e01008 l,
  $0e01f00 l, $0f00008 l, $0ffffe0 l, $1000008 l, $10fffe0 l,

\ Binary search packed 32-bit range table -> 4-bit flags for codepoint cp (0..0x10FFFF)
: ucp-flags ( cp -- flags )
  dup 0< over $10ffff > or if drop 0 exit then
  dup 128 < if
    \ Fast path for ASCII 0..127
    dup [char] 0 >= over [char] 9 <= and if drop UC-NUM UC-DEF or exit then
    dup [char] A >= over [char] Z <= and if drop UC-LET UC-DEF or exit then
    dup [char] a >= over [char] z <= and if drop UC-LET UC-DEF or exit then
    dup 32 = over 9 >= 2 pick 13 <= and or if drop UC-WS UC-DEF or exit then
    drop UC-DEF exit
  then
  { cp }
  0 { lo }
  UC-NRANGES 1- { hi }
  begin lo hi < while
    lo hi + 1+ 1 rshift { mid }
    uc-ranges mid 4 * + l@ 4 rshift cp <= if
      mid to lo
    else
      mid 1- to hi
    then
  repeat
  uc-ranges lo 4 * + l@ $0f and ;

\ Decode one UTF-8 codepoint starting at addr (< end). Returns ( cp next-addr ).
\ Invalid/truncated UTF-8 sequences consume 1 byte and yield U+FFFD.
: utf8-decode ( addr end -- cp next-addr )
  { p e }
  p e >= if 0 p exit then
  p c@ { b0 }
  b0 $80 < if b0 p 1+ exit then
  b0 $e0 and $c0 = p 2 + e <= and if
    p 1+ c@ { b1 }
    b1 $c0 and $80 = if
      b0 $1f and 6 lshift b1 $3f and or
      dup $80 >= if p 2 + exit then drop
    then
  then
  b0 $f0 and $e0 = p 3 + e <= and if
    p 1+ c@ { b1 } p 2 + c@ { b2 }
    b1 $c0 and $80 = b2 $c0 and $80 = and if
      b0 $0f and 12 lshift b1 $3f and 6 lshift or b2 $3f and or
      dup $800 >= over $d800 < 2 pick $dfff > or and if p 3 + exit then drop
    then
  then
  b0 $f8 and $f0 = p 4 + e <= and if
    p 1+ c@ { b1 } p 2 + c@ { b2 } p 3 + c@ { b3 }
    b1 $c0 and $80 = b2 $c0 and $80 = and b3 $c0 and $80 = and if
      b0 $07 and 18 lshift b1 $3f and 12 lshift or b2 $3f and 6 lshift or b3 $3f and or
      dup $10000 >= over $10ffff <= and if p 4 + exit then drop
    then
  then
  $fffd p 1+ ;
