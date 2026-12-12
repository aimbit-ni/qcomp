"""qcomp M1: strict design parsing, resolution of binding chains, rejection of every known bad input."""
from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qcomp import design as D

N31 = "Q1=TB Q12=O Q13=TB Q16=TB Q19=O Q20=O Q22=TF Q23=O Q25=TF"


def _write(folder: Path, name: str, text: str) -> Path:
    p = folder / name
    p.write_text(text)
    return p


class TestQcompDesign(unittest.TestCase):
    def test_valid_bindings_and_canonical_order(self) -> None:
        b = D.parse_bindings("Q25=TF Q1=TB Q12=O", 31)
        self.assertEqual(b, {25: "TF", 1: "TB", 12: "O"})
        self.assertEqual(D.parse_bindings(N31, 31)[22], "TF")

    def test_resolution_of_chains(self) -> None:
        b = D.parse_bindings(N31, 31)
        self.assertEqual(D.resolve(b, 1), ("reg", 0))
        self.assertEqual(D.resolve(b, 13), ("const", 0xFFFFFFFF))
        self.assertEqual(D.resolve(b, 22), ("const", 0xFFFFFFFF))
        self.assertEqual(D.resolve(b, 25), ("reg", 26))
        self.assertEqual(D.resolve(b, 5), ("reg", 5))

    def test_rejections(self) -> None:
        cases = [
            ("unknown token", "Q5=Z foo", 31),
            ("not supported", "Q5=XE", 31),
            ("not supported", "Q5=TT", 31),
            ("only unknown registers", "Q-1=Z", 31),
            ("only unknown registers", "Q-4=TB", 31),
            ("only unknown registers", "Q27=Z", 31),
            ("bound twice", "Q5=Z Q5=O", 31),
            ("cycle", "Q5=TF Q6=TB", 31),
            ("at least 16 steps", "", 15),
        ]
        for msg, text, steps in cases:
            with self.assertRaises(D.DesignError) as ctx:
                D.parse_bindings(text, steps)
            self.assertIn(msg, str(ctx.exception))

    def test_design_file_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ok = _write(t, "ok.toml",
                        '[design]\nname="x"\nspec="md5"\nsteps=31\nbindings="Q12=O"\n'
                        '[provenance]\nsource="nowhere"\nsha256="00"\n')
            d = D.load_design(ok)
            self.assertEqual(d.canonical_bindings(), "Q12=O")
            self.assertEqual(len(d.sha256()), 64)
            with self.assertRaises(D.DesignError) as ctx:
                D.check_provenance(d)
            self.assertIn("provenance source missing", str(ctx.exception))

            inline_sha = hashlib.sha256(b"Q12=O").hexdigest()
            inl = _write(t, "inline.toml",
                         f'[design]\nname="x"\nspec="md5"\nsteps=31\nbindings="Q12=O"\n'
                         f'[provenance]\nsource="inline"\nsha256="{inline_sha}"\n')
            D.check_provenance(D.load_design(inl))

            no_prov = _write(t, "noprov.toml", '[design]\nname="x"\nspec="md5"\nsteps=31\nbindings="Q12=O"\n')
            with self.assertRaises(D.DesignError) as ctx:
                D.load_design(no_prov)
            self.assertIn("[provenance]", str(ctx.exception))

            extra = _write(t, "extra.toml",
                           '[design]\nname="x"\nspec="md5"\nsteps=31\nbindings="Q12=O"\nfoo=1\n'
                           '[provenance]\nsource="a"\nsha256="b"\n')
            with self.assertRaises(D.DesignError) as ctx:
                D.load_design(extra)
            self.assertIn("unknown keys", str(ctx.exception))

            bound_free = _write(t, "bound_free.toml",
                                '[design]\nname="x"\nspec="md5"\nsteps=31\nbindings="Q12=O"\n'
                                '[provenance]\nsource="a"\nsha256="b"\n[forced]\nfree=["Q12"]\n')
            with self.assertRaises(D.DesignError) as ctx:
                D.load_design(bound_free)
            self.assertIn("is bound", str(ctx.exception))

    def test_repository_design_files_match_their_sources(self) -> None:
        folder = ROOT / "designs"
        files = sorted(folder.glob("*.toml"))
        self.assertEqual(len(files), 15, files)
        for f in files:
            d = D.load_design(f)
            D.check_provenance(d)


if __name__ == "__main__":
    unittest.main()
