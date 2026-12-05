.PHONY: data test

data:
	python -m data.generate_dataset --seed 42 --out data/
	python -m data.validate_dataset --data-dir data/ --seed 42 --check-determinism

test:
	python -m pytest -q
