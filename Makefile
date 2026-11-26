PY ?= python

.PHONY: all download data features train train_solar train_price backtest figures report notebook test clean

all: download data features train backtest figures report notebook

download:
	$(PY) -m src.data.download

data:
	$(PY) -m src.data.load

features:
	$(PY) -m src.features.build

train: train_solar train_price

train_solar:
	$(PY) -m src.models.solar

train_price:
	$(PY) -m src.models.price

backtest:
	$(PY) -m src.battery.backtest

figures:
	$(PY) -m src.reporting.figures

report:
	$(PY) -m src.reporting.report

notebook:
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/demo.ipynb

test:
	$(PY) -m pytest -q

clean:
	rm -rf data/processed/* reports/figures/*
