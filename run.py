"""
Entry point — start the FastAPI prediction service:

    python run.py

This just hands `service.app:app` to uvicorn. Train first so the model artifact
exists:  python -m service.train
"""
import uvicorn


def main() -> None:
    uvicorn.run("service.app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
