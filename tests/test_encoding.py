from pixel.encoding import encode_text, decode_pixels

def test_utf8_roundtrip():
    text = "Pixel: こんにちは 🌈"
    assert decode_pixels(encode_text(text)) == text
