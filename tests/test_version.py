"""Test consistency of code version numbers."""

import importlib.metadata
import json
import martini


class TestVersion:
    """Test consistency of code version numbers."""

    def test_code_version(self):
        """Check that code version matches pyproject.toml version."""
        assert importlib.metadata.version("astromartini") == martini.__version__

    def test_codemeta_version(self):
        """Check that codemeta.json is valid JSON, with the version of the package."""
        with open("codemeta.json") as f:
            codemeta = json.load(f)
        assert codemeta["version"] == importlib.metadata.version("astromartini")
