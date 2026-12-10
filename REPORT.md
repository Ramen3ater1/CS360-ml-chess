# Machine Learning Project 2: Guess the Elo
Shaun Jin, Amir Mohammed, Sam Cohen

This project can be replicated through the instructions given in the file `Data_pipeline.ipynb`

## Intro

Our project was largely motivated by the intriguing structure of chess, where the nature of its moves (how each move ripples through and affects all of the following) makes the analysis of games a perfect target for machine learning. After seeing humans try to guess the Elo (player rating) by analyzing the moves of a game, we wanted to see whether a machine could perform well with this task. 

## Dataset and cleaning

### Dataset
We downloaded a set of 6.2 million games from `arevel/chess-games` on Kaggle, which includes Elo, rating difference, opening, the moveset and more; however, our purposes only included inputting the moves as our features and targeting the Elo.

### Data selection and tidying

We then selected ~100,000 games of Classical and ~100,000 games of Blitz using a random seed; we hoped to if the time constraints of blitz made players move truer to their Elo (without the help of structured openings). Following this, we split train/val/test **by player** (grouped by White), purged val/test games whose players appear in train, and stripped rating + identity headers. Additionally, we capped our games at 100 half-moves to filter out endgame slog of repeated moves near stalemate, which keeps around 83-85% of games.

At this part, we ran into a problem with data leakage; there is a limited pool of users who make up the large majority of this game: if one is to show up as white in the training, they almost surely show up as black for some game in the test. To solve this, we created a mask to rein in our sampling, defaulting to "unseen" until a player appears in the training set. Once this player is flagged as seen, they can be separated out for our sampling in the validation/test set (dropping them altogether would wipe out our test set).

In order to make the standard algebraic notation (SAN) of chess easily processable for our neural net, we tokenized moves into integer sequences and shared vocab for both time controls.


## Architecture of our neural network



## Training



## Validation


## Results

As our baseline, we took the mean average error (MAE) gathered by comparing any input to the median Elo of our dataset ~(1700). In our case, this is preferable to mean squared error due to its interpretability with respect to actual Elo points; a residual of 100 Elo^2 is harder to comprehend than 10 Elo.



