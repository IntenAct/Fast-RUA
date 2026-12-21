"""Run the local capture gateway with PiPER sampling defaults."""

if __package__:
    from .local_gateway import main
else:
    from local_gateway import main


if __name__ == "__main__":
    main(temperature=0.35, top_p=0.9)
