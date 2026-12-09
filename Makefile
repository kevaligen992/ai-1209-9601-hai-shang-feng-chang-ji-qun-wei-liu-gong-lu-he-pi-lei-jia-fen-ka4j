PYTHON ?= python3
PYTHONPATH := src

.PHONY: test demo bench fault-replay serve clean

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m offshore_wake_reduce.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m offshore_wake_reduce.cli bench --items 400

fault-replay:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m offshore_wake_reduce.cli fault-replay

serve:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m offshore_wake_reduce.cli serve --host 0.0.0.0 --port 8000

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -f *.sqlite *.sqlite-wal *.sqlite-shm
