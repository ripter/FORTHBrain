\ 012D independent probe — boundaries that the 012C fixtures do not cover.
\ Run from the repository root on the documented ARM64 Gforth 1.0.2 environment
\ with FORTHBRAIN_SMOLLM2 and FORTHBRAIN_LIBDIR configured, e.g.
\   gforth-fast experiments/012d-independent-final-verification/probes/independent-contracts.fs
\ Data stack: ( -- )   FP stack: ( -- )   fd = -1 (no socket; writes may fail)
\ Evidence is direct state (HTTP status, four-cell RNG stream, ownership
\ pointers), never generated-text coincidence.
require ../../../tools/server/api.fs
require ../../../tests/test-paths.fs

Create body sbuf allot body sbuf-init
Create saved-rng 4 cells allot
Create long-stop 65 allot
Variable gen-ran

: watch-token ( tok step -- stop? ) ( F: -- ) 2drop true gen-ran ! false ;
: save-stream ( -- ) rng-s saved-rng 4 cells move ;
: stream-same? ( -- flag ) rng-s 4 cells saved-rng 4 cells compare 0= ;
: turn { fields len -- } ( F: -- )
  body sbuf-reset
  s\" {\"model\":\"smollm2\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":3"
  body sbuf-append
  fields len body sbuf-append [char] } body sbuf-c
  -1 body sbuf-a@ body sbuf-len@ api-chat-json ;
: long-prompt-turn ( -- ) ( F: -- )
  body sbuf-reset
  s\" {\"model\":\"smollm2\",\"messages\":[{\"role\":\"user\",\"content\":\"" body sbuf-append
  512 0 do s" abcdefghij " body sbuf-append loop
  s\" \"}],\"max_tokens\":3}" body sbuf-append
  -1 body sbuf-a@ body sbuf-len@ api-chat-json ;
: ownership-clear? ( -- flag ) gq-prompt @ 0= gq-ids @ 0= and ;

: check-contracts ( -- ) ( F: -- )
  cfg-init s" smollm2" dup cfg-alias-len ! cfg-alias swap move
  fb-test-smollm2$ 128 fb-load api-apply-chat-template
  depth fdepth { ds fs }
  save-stream

  \ D1 explicit seed: ongoing stream untouched, three real samples, no leak
  s\" ,\"seed\":123" turn
  ." D1 seeded samples=" fb-last-token-count . ." stream-preserved=" stream-same? . cr
  stream-same? 0= abort" D1 explicit seed perturbed the ongoing stream"
  fb-last-token-count 3 <> abort" D1 expected three samples"
  ownership-clear? 0= abort" D1 successful request retained storage"

  \ D2 rejected seed representations: no generation, HTTP 400 mapping, no
  \    stream or sampler effect. Rejection is proven by a token hook that
  \    would fire if the request reached generation.
  ['] watch-token fb-set-token-hook
  s\" ,\"seed\":\"abc\"" turn
  gen-ran @ abort" D2 string seed reached generation"
  s\" ,\"seed\":1.5" turn
  gen-ran @ abort" D2 fractional seed reached generation"
  s\" ,\"seed\":9223372036854775808" turn
  gen-ran @ abort" D2 above-range seed reached generation"
  s\" ,\"seed\":-9223372036854775809" turn
  gen-ran @ abort" D2 below-range seed reached generation"
  stream-same? 0= abort" D2 rejected seed perturbed the ongoing stream"
  ownership-clear? 0= abort" D2 rejected seed left request storage"
  s" json: expected a number" api-map-diag 400 <> abort" D2 seed diagnostic not mapped to 400"
  s" json: expected an integer" api-map-diag 400 <> abort" D2 integer diagnostic not mapped to 400"
  s" json: integer outside signed 64-bit range" api-map-diag 400 <> abort" D2 range diagnostic not mapped to 400"
  ." D2 rejected seeds did not reach generation; diagnostics map to 400" cr

  \ D3 stop limits on the HTTP path
  s\" ,\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\",\"f\",\"g\",\"h\",\"i\"]" turn
  api-err-status @ 400 <> abort" D3 nine stops accepted"
  s\" ,\"stop\":[]" turn
  api-err-status @ 400 <> abort" D3 empty stop array accepted"
  65 0 do [char] z long-stop i + c! loop
  body sbuf-reset
  s\" {\"model\":\"smollm2\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":3,\"stop\":\""
  body sbuf-append
  long-stop 65 body sbuf-append
  s\" \"}" body sbuf-append
  -1 body sbuf-a@ body sbuf-len@ api-chat-json
  api-err-status @ 400 <> abort" D3 65-byte stop accepted"
  stream-same? 0= abort" D3 rejected stop request perturbed the ongoing stream"
  s\" ,\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\",\"f\",\"g\",\"h\"]" turn
  gq-nstops @ 8 <> abort" D3 eight stops not admitted"
  ." D3 eight-stop admitted; samples=" fb-last-token-count . cr

  \ D4 request storage released after a post-tokenization rejection
  save-stream
  long-prompt-turn
  ." D4 over-capacity status=" api-err-status @ . cr
  api-err-status @ 400 <> abort" D4 over-capacity prompt not rejected with 400"
  ownership-clear? 0= abort" D4 over-capacity request retained storage"
  stream-same? 0= abort" D4 rejected request advanced the ongoing stream"

  \ D5 an unseeded request still draws from the ongoing stream
  s" " turn
  stream-same? abort" D5 unseeded turn did not advance the ongoing stream"
  depth ds <> fdepth fs <> or abort" D6 contract probe stack imbalance"
  fb-close body sbuf-free ;

check-contracts bye
