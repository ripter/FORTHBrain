require ../tools/server/api.fs
require test-paths.fs

Create expected-rng 4 cells allot
Create expected-ids 3 cells allot
Create body sbuf allot body sbuf-init
: turn { fields len -- } ( F: -- )
  body sbuf-reset
  s\" {\"model\":\"smollm2\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":3" body sbuf-append
  fields len body sbuf-append [char] } body sbuf-c
  -1 body sbuf-a@ body sbuf-len@ api-chat-json ;
: save-stream ( -- ) rng-s expected-rng 4 cells move ;
: same-stream? ( -- flag ) rng-s 4 cells expected-rng 4 cells compare 0= ;
: prob-turn ( -- ) s\" ,\"seed\":123" turn ;
Variable draw-interrupted
: interrupted-draw ( -- ) ( F: -- r ) true draw-interrupted ! -7113 throw ;
: cancel-after-sample ( token step -- stop ) ( F: -- )
  2drop true gq-transport-dead ! true ;
: malformed-number ( -- ) ( F: -- ) s" 1+2" json-parse json-free ;
: reject-range { a u -- } ( F: -- )
  a u json-parse { node }
  node ['] jn-int64 catch dup 0= abort" accepted out-of-range integer"
  error$ s" range" search nip nip 0= abort" missing range diagnostic"
  drop node json-free ;
: check-seeds ( -- ) ( F: -- )
  cfg-init s" smollm2" dup cfg-alias-len ! cfg-alias swap move
  fb-test-smollm2$ 128 fb-load api-apply-chat-template
  depth fdepth { ds fs }
  987 fb-seed save-stream prob-turn
  ." explicit preserved stream: " same-stream? . cr
  same-stream? 0= abort" explicit seed perturbed stream"
  fb-last-token-count 3 <> abort" expected three samples"
  cgen-out-ids expected-ids 3 cells move
  prob-turn
  cgen-out-ids 3 cells expected-ids 3 cells compare abort" seeded IDs differ"
  s" " turn same-stream? abort" omitted seed did not advance stream"
  save-stream
  987 fb-seed s\" ,\"seed\":null" turn same-stream? 0= abort" null differs"
  987 fb-seed s\" ,\"seed\":-1" turn same-stream? 0= abort" sentinel differs"
  prob-turn same-stream? 0= abort" seeded turn perturbed next unseeded turn"
  ['] interrupted-draw is rng-uniform prob-turn
  ['] rng-f64 is rng-uniform
  draw-interrupted @ 0= abort" no exceptional draw"
  same-stream? 0= abort" exceptional generation leaked request seed"
  action-of on-gen-token { saved-hook }
  ['] cancel-after-sample fb-set-token-hook prob-turn
  saved-hook fb-set-token-hook
  gq-transport-dead @ 0= abort" cancellation did not execute"
  same-stream? 0= abort" cancelled turn leaked request seed"
  s\" ,\"seed\":987,\"temperature\":0" turn
  same-stream? 0= abort" greedy leaked request seed"
  s" -9223372036854775809" reject-range
  s" 9223372036854775808" reject-range
  s" 340282366920938463463374607431768211457" reject-range
  s" -9223372036854775808" decimal-cell? 0= abort" rejected min" drop
  s" 9223372036854775807" decimal-cell? 0= abort" rejected max" drop
  ['] malformed-number catch 0= abort" accepted malformed integer as overflow"
  ." stream after three draws: " 4 0 do rng-s i cells + @ u. loop cr
  depth ds <> fdepth fs <> or abort" seed stack imbalance"
  fb-close body sbuf-free ;
check-seeds bye
