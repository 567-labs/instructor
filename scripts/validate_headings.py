"""Compatibility command for `python -m scripts.check_docs headings`."""

if __name__ == "__main__":
    if __package__:
        from .check_docs import main
    else:
        from check_docs import main

    main("headings")
