# Machine Learning Project 2: Guess the Elo
Shaun Jin, Amir Mohammed, Sam Cohen

This project can be replicated through the instructions given in the notebook `Data_pipeline.ipynb`.

## Intro

Our project was largely motivated by the intriguing structure of chess, where the nature of its moves (how each move ripples through and affects all of the following) makes the analysis of games a perfect target for machine learning. After seeing humans try to guess the Elo (rating) of a player by analyzing the moves of a game, we wanted to see whether a machine could perform well at this task by only using an inputted move sequence. 

## Division of labor

We worked together to brainstorm the framework of our project and plan out the process and presentation. As for individual work, Shaun completed the data cleaning, splitting, and masking, Amir was the engine behind most of our model implementation (with some help from Sam and Shaun), and Sam largely compiled the slideshow and report.

## Assumptions

We entered this project with a few base assumptions:
1. There is a strong positive correlation between Elo and move quality
2. A player is always trying to make the best move they can (no cheating or sandbagging)
3. A single game can provide a good enough snapshot of skill
4. Elo ratings are relatively stable (accounts aren’t new with volatile Elo)


## Dataset and cleaning

### Dataset (input and output)
We downloaded a set of 6.2 million games from `arevel/chess-games` on Kaggle, which includes Elo, rating difference, opening, the moveset and more; however, our purposes only included inputting the moves as our features and targeting the Elo. Initially, we hoped to work with each player's individual Elo, but as we continued down this path, we realized that this shrank our sample of moves and created additional complications with regard to the interplay between a player and their opponents' moves. As such, we decided to work with the average Elo of the two players, for LiChess skill-based matchmaking would leave these values relatively close and simplify our model by training toward a singular target.

Here is a sample of what our data looked like:

| | Event | White | Black | Result | UTCDate | UTCTime | WhiteElo | BlackElo | WhiteRatingDiff | BlackRatingDiff | ECO | Opening | TimeControl | Termination | AN |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :--- | :--- |
| **0** | Classical | eisaaaa | HAMID449 | 1-0 | 2016.06.30 | 22:00:01 | 1901 | 1896 | 11.0 | -11.0 | D10 | Slav Defense | 300+5 | Time forfeit | 1. d4 d5 2. c4 c6 3. e3 a6... |
| **1** | Blitz | go4jas | Sergei1973 | 0-1 | 2016.06.30 | 22:00:01 | 1641 | 1627 | -11.0 | 12.0 | C20 | King's Pawn Opening: 2.b3 | 300+0 | Normal | 1. e4 e5 2. b3 Nf6 3. Bb2 Nc6... |
| **2** | Blitz tournament | Evangelistaizac | kafune | 1-0 | 2016.06.30 | 22:00:02 | 1647 | 1688 | 13.0 | -13.0 | B01 | Scandinavian Defense: Mieses-Kotroc Variation | 180+0 | Time forfeit | 1. e4 d5 2. exd5 Qxd5 3. Nf3 Bg4.... |


### Data selection and tidying

We then selected ~100,000 games of Classical and ~100,000 games of Blitz using a random seed; we hoped to test if the time constraints of blitz made players move truer to their Elo (without the help of structured openings). Following this, we split train/val/test **by player** (grouped by White), purged val/test games whose players appear in train, and stripped rating + identity headers. Additionally, we capped our games at 100 half-moves to filter out endgame slog of repeated moves near stalemate, which keeps around 83-85% of games.

At this part, we ran into a problem with data leakage; there is a limited pool of users who make up the large majority of this game: if one is to show up as white in the training, they almost surely show up as black for some game in the test. To solve this, we created a mask to rein in our sampling, defaulting to "unseen" until a player appears in the training set. Once this player is flagged as seen, they can be separated out for our MAE calculations in the validation/test set (dropping them altogether would wipe out our test set).

In order to make the standard algebraic notation (SAN) of chess easily processable for our neural net, we tokenized moves into integer sequences and shared vocab for both time controls.


## Architecture of our neural network

### Training

We did some good fiddling with the configurations of the neural network, as well as the batch size and learning rate. In the end, we settled upon a batch size of 256 and a learning rate of $\eta = 0.0001$, along with the linear neural network below.

```mermaid
flowchart TD
    subgraph Stage1["1. Input & Embedding"]
        direction LR
        In(["Input<br/>(Batch, MAX_PLY)"]) --> Emb["nn.Embedding<br/>(VOCAB_SIZE, EMBED_DIM)"] --> Flat["nn.Flatten<br/>(MAX_PLY * EMBED_DIM)"]
    end

    subgraph Stage2["2. Hidden Layers (Feature Extraction)"]
        direction LR
        L1["Linear(MAX_PLY*EMBED_DIM → 160)<br/>+ ReLU"] --> L2["Linear(160 → 80)<br/>+ ReLU"] --> L3["Linear(80 → 40)<br/>+ ReLU"]
    end

    subgraph Stage3["3. Output Head"]
        direction LR
        L4["Linear(40 → 10)<br/>+ ReLU"] --> L5["Linear(10 → 1)"] --> Out(["Output<br/>Elo)"])
    end

    Stage1 --> Stage2 --> Stage3
```


### Validation

<img width="573" height="455" alt="image" src="https://github.com/user-attachments/assets/a32d2139-5c3e-4a36-b14e-62e3831666fd" />


## Results


### Baseline
As our baseline, we took the mean average error (MAE) gathered by comparing any input to the median Elo of our dataset (outputted to baseline_median.csv). In our case, this is preferable to mean squared error due to its interpretability with respect to actual Elo points; a residual of 100 Elo^2 is harder to comprehend than 10 Elo.


| train_on | median_elo | val_Classical_MAE | val_Blitz_MAE | test_Classical_MAE | test_Blitz_MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Classical | 1700.0 | 185.9 | 220.7 | 190.1 | 217.7 |
| Blitz | 1738.0 | 188.7 | 216.9 | 192.6 | 215.6 |
| Both | 1718.0 | 186.6 | 218.4 | 190.7 | 216.2 |

### Our model


## Conclusion



## Limitations

1. The instability of Elo (especially over small samples)
We recommend that this system be used for a larger set of games, as the game-to-game variance in appeared Elo score is strong enough to disrupt a lot of the signal that would be present. This can even be seen in Chess.com's estimated match ratings (where I (1000 Elo) have played poorly enough to get 200 Elo match ratings before). These differences just do not stabilize quickly enough for one game to be especially useful in estiamting actual Elo, but instead may provide some utility at showing how well a player did in a specific game.

2. Data leakage
The limited pool of players makes it impossible to avoid players appearing in both training/validation/test, so we combat this by testing MAE only on unseen players, as to prevent this bias from coming through.


4. Dependence on opponent skill
The possible move sequences for a player are largely shaped by the inputs of the opponent, where a lower rated player's blunders may lead to obvious moves that wouldn't be needed at a high level. This can be solved by filtering the data by difference in Elo as to prevent gaps too wide from appearing in the data.

5. Our model does not take in move-by-move analysis
The results would be stronger if we inputted board state and centipawn analysis (as from Stockfish) alongside our move inputs, but this felt incorrect as it would involve using others' neural networks to supplant our information. The question we were hoping to answer involved taking a singular neural network to guess based on the moves alone.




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



