import Lake
open Lake DSL
package «pixel-formal» where
  version := v!"0.1.0"
require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git"
lean_lib Pixel
