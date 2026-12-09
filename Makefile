.PHONY: data test

data:        ## clean -> split -> format -> validate (fails on a data error)
	uv run python -m ledgar_ft.data.pipeline

test:
	uv run --with pytest pytest -q -p no:cacheprovider tests/
