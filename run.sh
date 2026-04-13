#!/bin/bash
pip install -r requirement.txt
python -c "from model import train_model; train_model()"
python app.py
