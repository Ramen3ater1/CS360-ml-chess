# Machine Learning Project 2: Guess the Elo
Shaun Jin, Amir Mohammed, Sam Cohen

This project can be replicated through the instructions given in the file `Data_pipeline.ipynb`

## Intro

Our project was largely motivated by the intriguing structure of chess, where the nature of its moves (how each move ripples through and affects all of the following) makes the analysis of games a perfect target for machine learning. After seeing humans try to guess the Elo (player rating) by analyzing the moves of a game, we wanted to see whether a machine could perform well with this task. 

## Assumptions

We entered this project with a few base assumptions:
1. There is a strong positive correlation between Elo and move quality
2. A player is always trying to make the best move they can (no cheating or sandbagging)
3. A single game can provide a good enough snapshot of skill
4. Elo ratings are relatively stable (accounts aren’t new with volatile Elo)


## Dataset and cleaning

### Dataset (input and output)
We downloaded a set of 6.2 million games from `arevel/chess-games` on Kaggle, which includes Elo, rating difference, opening, the moveset and more; however, our purposes only included inputting the moves as our features and targeting the Elo.

Here is a sample of what our data looked like:

| | Event | White | Black | Result | UTCDate | UTCTime | WhiteElo | BlackElo | WhiteRatingDiff | BlackRatingDiff | ECO | Opening | TimeControl | Termination | AN |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :--- | :--- |
| **0** | Classical | eisaaaa | HAMID449 | 1-0 | 2016.06.30 | 22:00:01 | 1901 | 1896 | 11.0 | -11.0 | D10 | Slav Defense | 300+5 | Time forfeit | 1. d4 d5 2. c4 c6 3. e3 a6... |
| **1** | Blitz | go4jas | Sergei1973 | 0-1 | 2016.06.30 | 22:00:01 | 1641 | 1627 | -11.0 | 12.0 | C20 | King's Pawn Opening: 2.b3 | 300+0 | Normal | 1. e4 e5 2. b3 Nf6 3. Bb2 Nc6... |
| **2** | Blitz tournament | Evangelistaizac | kafune | 1-0 | 2016.06.30 | 22:00:02 | 1647 | 1688 | 13.0 | -13.0 | B01 | Scandinavian Defense: Mieses-Kotroc Variation | 180+0 | Time forfeit | 1. e4 d5 2. exd5 Qxd5 3. Nf3 Bg4.... |


### Data selection and tidying

We then selected ~100,000 games of Classical and ~100,000 games of Blitz using a random seed; we hoped to if the time constraints of blitz made players move truer to their Elo (without the help of structured openings). Following this, we split train/val/test **by player** (grouped by White), purged val/test games whose players appear in train, and stripped rating + identity headers. Additionally, we capped our games at 100 half-moves to filter out endgame slog of repeated moves near stalemate, which keeps around 83-85% of games.

At this part, we ran into a problem with data leakage; there is a limited pool of users who make up the large majority of this game: if one is to show up as white in the training, they almost surely show up as black for some game in the test. To solve this, we created a mask to rein in our sampling, defaulting to "unseen" until a player appears in the training set. Once this player is flagged as seen, they can be separated out for our sampling in the validation/test set (dropping them altogether would wipe out our test set).

In order to make the standard algebraic notation (SAN) of chess easily processable for our neural net, we tokenized moves into integer sequences and shared vocab for both time controls.


## Architecture of our neural network


### Models


## Training



## Validation


## Results

As our baseline, we took the mean average error (MAE) gathered by comparing any input to the median Elo of our dataset (outputted to baseline_median.csv). In our case, this is preferable to mean squared error due to its interpretability with respect to actual Elo points; a residual of 100 Elo^2 is harder to comprehend than 10 Elo.


| train_on | median_elo | val_Classical_MAE | val_Blitz_MAE | test_Classical_MAE | test_Blitz_MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Classical | 1700.0 | 185.9 | 220.7 | 190.1 | 217.7 |
| Blitz | 1738.0 | 188.7 | 216.9 | 192.6 | 215.6 |
| Both | 1718.0 | 186.6 | 218.4 | 190.7 | 216.2 |


## Conclusion


## Limitations




## Social and ethical implications

Though there are no extremely obvious social/ethical implications to a model that guesses Elo, there are some smaller biases and possibilities that could have negative effects. The utility of this model is to run individual games through a model and see how well they grade out, allowing us to go from an over-the-board game to an online match rating. There is definitely the concerns of privacy, where though people may know that LiChess is open source, they may be uncomfortable with their chess data being used to feed a neural network. Additionally, with regards to the actual gameplay, a neural network that is trained on some games might punish players with more creative playstyles that are unseen to the model (the model may not like the incredible sacrifices of Mikhail Tal because it lacks the data to quantify this out-of-the-box thinking). Finally, there is a possibility that our neural network could be used to make accusations of cheating for a player whose scores far outclass their actual Elo. Though there is the positive aspect of upholding social expectations of fair play, there also lies the distinct possibility that any unreliability in this model could lead to false accusations of cheating, which we have seen have broader negative effects on the chess community (rest in peace Daniel Naroditsky).

## Future work

Some ideas for future directions of our project:
1. Work with larger sample of games -> see if accuracy improves
2. Cut out the opening stage -> account for rote memorization of openings
3. Import board state -> try to predict which moves will be played
4. Train a bot to play based on an inputted Elo -> output most likely moves



## References

1. Dataset https://www.kaggle.com/datasets/arevel/chess-games
2. PyTorch documentation https://docs.pytorch.org/tutorials/beginner/blitz/neural_networks_tutorial.html
3. Neural network implementation https://medium.com/@sahin.samia/train-a-neural-network-in-pytorch-a-complete-beginners-walkthrough-3897d18d6078
4. The Impact of Artificial Intelligence on the Chess World https://pmc.ncbi.nlm.nih.gov/articles/PMC7759436/



