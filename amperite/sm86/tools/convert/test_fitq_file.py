"""fitq_file against the test vectors of the FITQ 1.0 specification (section 6.8, CC BY 4.0, Copyright 2026 Morrowmake):
one 256-value tile a code type and rings of 160 and 32 values, streams from xorshift32."""
import numpy as np

import fitq_file as F

# code, unit (fp32 bits), then for rings of 256, 160 and 32 values: (sum, check), and w[0:8] of the tile (s_row 0x3555)
VECTORS = [
    ("t2", 0x3C99E99B, [(32953, 0x0043D88E)],
     "BF2DADD8 3E824B99 BD6FEDC0 3E045C8C BF240FD8 3F014321 BDEB5EDD BE87C7B6"),
    ("t2p5", 0x3CA84241, [(31815, 0x003F11F1), (20388, 0x00199276), (3584, 0x0000DE96)],
     "3E17B545 BE8D6D5D BD9F2EBE BE0EAC46 BE7ED16F BE9EF32B 3F22568A 3E876E60"),
    ("t3", 0x3CAB35F1, [(33981, 0x0040FF36), (20040, 0x0018BCCD), (4353, 0x00011CC9)],
     "3F5553CD 3EA2C4EE 3F38CC96 3E21806D BC8664F3 3DC2A06B 3E1A5E9F BE1F70A7"),
    ("t3p5", 0x3E14F4B8, [(5395, 0x000A6906), (3394, 0x00042672), (633, 0x00002C29)],
     "BF3A2642 BEADBD4F 3E14EB69 00000000 BEC68F36 BEC68F36 3F5F611D 3EF83304"),
    ("t4", 0x3DF62ACF, [(7444, 0x000E8E63), (4656, 0x0005B47D), (879, 0x000039F6)],
     "3E0F8FFF 3DCD16DA BEAE536D 3E99D124 BF002E49 3DCD16DA 3F2932DA 3F14B092"),
    ("t5", 0x3D073D59, [(29464, 0x00395CEA), (18894, 0x00173B1B), (3459, 0x0000DCD3)],
     "BD4ACF58 3E5BB5F4 BD92794E 3F089D72 BECDA073 BD92794E 3E8A05FF 3E39E8BB"),
    ("t6", 0x3D16A4F8, [(29236, 0x0038D490), (18658, 0x0016F249), (3540, 0x0000E2CD)],
     "BE03C81C BCFB0341 3D2FB57B 3F2B009E BE86EB59 3DBC4270 3F087CF8 3F1509EF"),
]


# the two rings whose printed streams are not the start of the xorshift sequence
RING_160 = {
    "t2p5": "F41BFF65 F514495E FBC95F61 D487F913 5F1414E1 6C831E85 E5249CAC A095D974 "
            "6CD1C189 C8F9B4D9 323F96E8 DCBC25B9 596E0000",
    "t3": "ECDB3505 C501D738 0333B1AB D5DB8E28 27C558C7 17622B89 10777280 3AC6BFF3 "
          "4A2D848F AD3F23F1 6165CD71 C1BBA394 0CE65770 070EBAF4 DA5A095C",
}


def xorshift(n):
    x, out = 0x12345678, []
    for _ in range(n):
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        out.append(x)
    return np.array(out, np.uint32)


def main():
    bad = 0
    for code, unit_bits, sums, w8 in VECTORS:
        for n_values, (want_sum, want_check) in zip((256, 160, 32), sums):
            words = xorshift(F.ring_words(code, n_values))
            coarse_bits = n_values // 4 * F.CODES[code][1]
            last = (coarse_bits + 31) // 32 - 1
            words[last] &= np.uint32((0xFFFFFFFF << (32 * (last + 1) - coarse_bits)) & 0xFFFFFFFF)   # zero pad bits
            if n_values == 160 and code in RING_160:
                words = np.array([int(v, 16) for v in RING_160[code].split()], np.uint32)
            q = F.decode(words[None], code, n_values)[0].astype(np.uint64)
            got = int(q.sum()), int((q * np.arange(1, n_values + 1, dtype=np.uint64)).sum() & 0xFFFFFFFF)
            ok = got == (want_sum, want_check)
            if n_values == 256:
                unit = np.frombuffer(np.uint32(unit_bits).tobytes(), np.float32)[0]
                s_row = np.frombuffer(np.uint16(0x3555).tobytes(), np.float16)[0].astype(np.float32)
                w = (q[:8].astype(np.float32) - np.float32(F.CODES[code][6] / 256)) * unit * s_row
                ok = ok and " ".join(f"{v:08X}" for v in w.view(np.uint32)) == w8
            bad += not ok
            print(f"{'PASS' if ok else 'FAIL'} {code} {n_values}")
    h = np.array([[(-1) ** bin(i & j).count("1") for j in range(8)] for i in range(8)]) / np.sqrt(8)
    x = np.random.default_rng(0).standard_normal((3, 16))
    if not np.allclose(F.had(x, 8), (x.reshape(3, 2, 8) @ h).reshape(3, 16)):
        bad += 1
        print("FAIL had")
    raise SystemExit(f"{bad} failed" if bad else 0)


if __name__ == "__main__":
    main()
