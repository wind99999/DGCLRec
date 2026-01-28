

## Environment

- python == 3.12.4
- pytorch == 2.4.1 (cuda:12.4)
- torch-sparse == 0.6.18
- scipy == 1.13.1
- numpy == 1.26.4



## How to run the codes

The command lines to train DGCLRec on the three datasets are as below. The un-specified hyperparameters in the commands are set as default.

- Last.FM

  `python main.py --data lastfm --scl_reg2 0.5 --epoch 300 `
- Yelp

  `python main.py --data yelp --epoch 150`
- BeerAdvocate:

  `python main.py --data beer --lambda0 1e-2  --epoch 150`

