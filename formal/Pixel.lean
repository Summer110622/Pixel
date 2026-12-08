import Mathlib

/-!
Formal capacity facts for Pixel.
These theorems concern finite representational state counts only.
They do not prove semantic expressivity, neural learnability, or model quality.
-/
namespace Pixel

abbrev Byte := Fin 256
abbrev RGB := Byte × Byte × Byte

theorem rgb_pixel_card : Fintype.card RGB = 256 ^ 3 := by
  norm_num [RGB, Byte, Fintype.card_prod]

theorem rgb_pixel_card_eq : Fintype.card RGB = 16777216 := by
  norm_num [rgb_pixel_card]

abbrev PixelSeq (n : ℕ) := Fin n → RGB

theorem pixel_sequence_card (n : ℕ) :
    Fintype.card (PixelSeq n) = (256 ^ 3) ^ n := by
  simp only [PixelSeq, Fintype.card_fun, Fintype.card_fin, rgb_pixel_card]

theorem pixel_sequence_card_eq (n : ℕ) :
    Fintype.card (PixelSeq n) = 2 ^ (24 * n) := by
  rw [pixel_sequence_card]
  rw [show 256 ^ 3 = 2 ^ 24 by norm_num]
  rw [← pow_mul]

end Pixel
