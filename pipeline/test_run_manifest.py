#!/usr/bin/env python3
"""Standard-library tests for render-round reproducibility manifests."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import run_manifest


class RunManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.code = self.root / "pipeline"
        self.code.mkdir()
        for name in run_manifest.CODE_FILES:
            (self.code / name).write_text(f"# {name}\n", encoding="utf-8")
        self.models = self.code / "models"
        self.models.mkdir()
        (self.models / "model.safetensors").write_bytes(b"model weights")
        self.round = self.root / "round-001"
        self.round.mkdir()
        self.init = self.root / "init.png"
        self.init.write_bytes(b"init image")
        self.parent = self.root / "parent.png"
        self.parent.write_bytes(b"parent image")
        self.jobs = [{
            "id": "study-a", "seed": 42, "prompt": "ink and water",
            "init": str(self.init), "parent": str(self.parent),
            "steps": 250, "skip": 0.5,
        }]
        (self.round / "jobs.json").write_text(json.dumps(self.jobs), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def write(self, status="running"):
        return run_manifest.write_manifest(
            self.round, self.jobs, status, self.code, self.models
        )

    def verify(self):
        return run_manifest.verify_manifest(self.round, self.code, self.models)

    def test_records_settings_seeds_code_models_inputs_and_outputs(self):
        (self.round / "study-a.png").write_bytes(b"rendered pixels")
        manifest = self.write()
        self.assertEqual(manifest["format"], run_manifest.FORMAT)
        self.assertEqual(manifest["jobs"][0]["seed"], 42)
        self.assertEqual(manifest["jobs"][0]["steps"], 250)
        self.assertEqual(
            manifest["code"]["classic_disco.py"]["sha256"],
            hashlib.sha256(b"# classic_disco.py\n").hexdigest(),
        )
        self.assertEqual(manifest["models"]["model.safetensors"]["size"], 13)
        self.assertEqual(manifest["inputs"][str(self.init)]["size"], 10)
        self.assertEqual(manifest["outputs"]["study-a.png"]["size"], 15)
        self.assertEqual(self.verify(), [])
        saved = json.loads((self.round / run_manifest.MANIFEST_NAME).read_text())
        self.assertEqual(saved, manifest)

    def test_verify_detects_output_input_model_and_code_changes(self):
        (self.round / "study-a.png").write_bytes(b"before")
        self.write("completed")
        mutations = [
            (self.round / "study-a.png", b"after", "outputs"),
            (self.init, b"changed", "inputs"),
            (self.models / "model.safetensors", b"changed", "models"),
            (self.code / "classic_disco.py", b"changed", "code"),
        ]
        for path, data, section in mutations:
            with self.subTest(section=section):
                original = path.read_bytes()
                path.write_bytes(data)
                self.assertIn(section, self.verify())
                path.write_bytes(original)
                self.assertEqual(self.verify(), [])

    def test_update_refreshes_outputs_without_rehashing_large_inputs(self):
        self.write("running")
        recorded_code = json.loads((self.round / run_manifest.MANIFEST_NAME).read_text())["code"]
        (self.code / "classic_disco.py").write_text("# changed during run\n")
        (self.round / "metrics.json").write_text('{"study-a": {}}')
        updated = run_manifest.update_manifest(self.round, "completed")
        self.assertEqual(updated["status"], "completed")
        self.assertEqual(updated["code"], recorded_code)
        self.assertIn("metrics.json", updated["outputs"])
        self.assertIn("code", self.verify())

    def test_missing_files_are_recorded_and_detected(self):
        self.init.unlink()
        manifest = self.write()
        self.assertEqual(manifest["inputs"][str(self.init)], {"missing": True})
        self.init.write_bytes(b"appeared later")
        self.assertIn("inputs", self.verify())

    def test_invalid_jobs_are_rejected(self):
        bad_jobs = [
            [{"id": "a", "seed": True}],
            [{"id": "a", "seed": 1.5}],
            [{"id": "a", "seed": 1}, {"id": "a", "seed": 2}],
            [{"seed": 1}],
        ]
        for jobs in bad_jobs:
            with self.subTest(jobs=jobs), self.assertRaises(ValueError):
                run_manifest.build_manifest(self.round, jobs, "running", self.code, self.models)

    def test_extra_output_is_a_verification_mismatch(self):
        self.write("completed")
        self.assertEqual(self.verify(), [])
        (self.round / "unexpected.png").write_bytes(b"new")
        self.assertIn("outputs", self.verify())


if __name__ == "__main__":
    unittest.main()
