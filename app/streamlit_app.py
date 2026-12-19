"""Entry point for the Streamlit dashboard (caz.dashboard).

Run from the project root:
    uv run streamlit run app/streamlit_app.py

On Streamlit Community Cloud the project is not installed as a package, only the slim
app/requirements.txt next to this file, so src/ is put on the import path here.
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from caz.dashboard import main  # noqa: E402

main()
