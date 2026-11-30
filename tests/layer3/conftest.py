"""Layer 3 needs Pillow and PyYAML (requirements-layer3.txt); without them its tests are skipped, not failed."""
import pytest

pytest.importorskip("PIL", reason="Layer 3 needs Pillow (pip install -r requirements-layer3.txt)")
pytest.importorskip("yaml", reason="Layer 3 needs PyYAML (pip install -r requirements-layer3.txt)")
