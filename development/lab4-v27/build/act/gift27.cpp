// Keep the original action representation and train a new public exchange policy.
#define NIN CORE_IN
#define roll25 original_roll
#define trace25 original_trace
#define live original_live
#define pick original_pick
#define begin25 original_begin
#define Fn OldFn
#include "schoolpass25.cpp"
#undef Fn
#undef begin25
#undef pick
#undef live
#undef trace25
#undef roll25
#undef NIN
using Basic=Pass;
constexpr int NS=3,NIN=CORE_IN+NS*32+64;
#include "exchange27.h"
