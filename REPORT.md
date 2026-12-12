# Machine Learning Project 2: Guess the Elo
Shaun Jin, Amir Mohammed, Sam Cohen

This project can be replicated through the instructions given in the notebook `Data_pipeline.ipynb`.

## Intro

Our project was largely motivated by the intriguing structure of chess, where the nature of its moves (how each move ripples through and affects all of the following) makes the analysis of games a perfect target for machine learning. After seeing humans try to guess the Elo (rating) of a player by analyzing the moves of a game, we wanted to see whether a machine could perform well at this task by only using an inputted move sequence. 

## Division of labor

We worked together to brainstorm the framework of our project and plan out the process and presentation. As for individual work, Shaun completed the data cleaning, splitting, and masking, Amir implemented the foundation for our model from which we built upon (Sam helped with the unseen mask + training on multiple datasets while Shaun helped with data shuffling/standardization), and Sam largely compiled the slideshow and report. Shaun constructed the CNN, Amir worked on a single game guesser, and Sam loaded data, debugged, and worked on validation.

## Assumptions

We entered this project with a few base assumptions:
1. There is a strong positive correlation between Elo and move quality
2. A player is always trying to make the best move they can (no cheating or sandbagging)
3. A single game can provide a good enough snapshot of skill
4. Elo ratings are relatively stable (accounts aren’t new with volatile Elo)


## Dataset and cleaning

### Dataset (input and output)
We downloaded a set of 6.2 million games from `arevel/chess-games` on Kaggle, which includes Elo, rating difference, opening, the moveset and more; however, our purposes only included inputting the moves as our features and targeting the average Elo. 

| Feature | Description | Example | Used as |
|---|---|---|---|
| `Event` | Game type / event name from the Lichess game header | `Blitz tournament` | Filter (time-control category) |
| `White` | Username of the player with the white pieces | `magnus_fan99` | Player-grouped split only (never a model input) |
| `Black` | Username of the player with the black pieces | `knightrider` | Player-grouped split only (never a model input) |
| `Result` | Game outcome: `1-0` white wins, `0-1` black wins, `1/2-1/2` draw | `1-0` | Dropped |
| `UTCDate` | Date the game was played (UTC) | `2016.06.30` | De-duplication only |
| `UTCTime` | Time the game started (UTC) | `22:00:01` | De-duplication only |
| `WhiteElo` | White's rating before the game | `1901` | **Target** |
| `BlackElo` | Black's rating before the game | `1896` | **Target** |
| `WhiteRatingDiff` | White's rating change after the game | `+11` | Dropped (leaks the target) |
| `BlackRatingDiff` | Black's rating change after the game | `-11` | Dropped (leaks the target) |
| `ECO` | Encyclopaedia of Chess Openings code for the opening | `C00` | Dropped (derivable from moves) |
| `Opening` | Name of the opening | `French Defense: Normal Variation` | Dropped (derivable from moves) |
| `TimeControl` | Base time in seconds + increment per move in seconds | `300+0` (5 min, no increment) | Not a model input |
| `Termination` | How the game ended | `Normal`, `Time forfeit`, `Abandoned`, `Rules infraction` | Filter (drop `Abandoned`, `Rules infraction`) |
| `AN` | Full move list in algebraic notation, may include engine eval/clock comments | `1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1-0` | **Only model input** (after cleaning → `e4 e5 Nf3 Nc6 Bb5 a6`) |

Initially, we hoped to work with each player's individual Elo, but as we continued down this path, we realized that this shrank our sample of moves and created additional complications with regard to the interplay between a player and their opponents' moves. As such, we decided to work with the average Elo of the two players, for LiChess skill-based matchmaking would leave these values relatively close and simplify our model by training toward a singular target.

Here is a sample of what our data looked like:

| | Event | White | Black | Result | UTCDate | UTCTime | WhiteElo | BlackElo | WhiteRatingDiff | BlackRatingDiff | ECO | Opening | TimeControl | Termination | AN |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :--- | :--- |
| **0** | Classical | eisaaaa | HAMID449 | 1-0 | 2016.06.30 | 22:00:01 | 1901 | 1896 | 11.0 | -11.0 | D10 | Slav Defense | 300+5 | Time forfeit | 1. d4 d5 2. c4 c6 3. e3 a6... |
| **1** | Blitz | go4jas | Sergei1973 | 0-1 | 2016.06.30 | 22:00:01 | 1641 | 1627 | -11.0 | 12.0 | C20 | King's Pawn Opening: 2.b3 | 300+0 | Normal | 1. e4 e5 2. b3 Nf6 3. Bb2 Nc6... |
| **2** | Blitz tournament | Evangelistaizac | kafune | 1-0 | 2016.06.30 | 22:00:02 | 1647 | 1688 | 13.0 | -13.0 | B01 | Scandinavian Defense: Mieses-Kotroc Variation | 180+0 | Time forfeit | 1. e4 d5 2. exd5 Qxd5 3. Nf3 Bg4.... |


### Data selection and tidying

We then selected ~100,000 games of Classical and ~100,000 games of Blitz using a random seed; we hoped to test if the time constraints of blitz made players move truer to their Elo (without the help of structured openings). Following this, we split train/val/test **by player** (grouped by White), purged val/test games whose players appear in train, and stripped rating + identity headers. Additionally, we capped our games at 100 half-moves to filter out endgame slog of repeated moves near stalemate, which keeps around 83-85% of games.

At this part, we ran into a problem with data leakage; there is a limited pool of users who make up the large majority of this game: if one is to show up as white in the training, they almost surely show up as black for some game in the test. To solve this, we created a mask to rein in our sampling, defaulting to "unseen" until a player appears in the training set. Once this player is flagged as seen, they can be separated out for our MAE calculations in the validation/test set (dropping them altogether would wipe out our test set).

```
train_players = set(tr.White) | set(tr.Black)
kept['white_seen'] = (kept.split != 'train') & kept.White.isin(train_players)
kept['black_seen'] = (kept.split != 'train') & kept.Black.isin(train_players)
leak = kept.white_seen | kept.black_seen
n_eval = int((kept.split != 'train').sum())
keep_frac = 1 - leak.sum() / max(n_eval, 1)
```

In order to make the standard algebraic notation (SAN) of chess easily processable for our neural net, we tokenized moves into integer sequences and shared vocab for both time controls.

```
def encode(moves):
    X = np.zeros((len(moves), MAX_PLY), dtype=np.int32)
    L = np.zeros(len(moves), dtype=np.int32)
    for i, m in enumerate(moves):
        ids = [stoi.get(t, UNK) for t in m.split()[:MAX_PLY]]
        X[i, :len(ids)] = ids
        L[i] = len(ids)
    return X, L
```


## Creation of our neural network

### Training

We did some good fiddling with the configurations of the neural network, as well as the batch size and learning rate. In the end, we settled upon a batch size of 256 and a learning rate of $\eta = 0.001$. In the end, we had two different configurations, one MLP and one CNN.

-----

**Target standardization.** The network is trained to predict z = (y − μ) / σ,
and its outputs are converted back with ŷ = z·σ + μ before any evaluation. With
an L1 loss, the loss in z-units is the loss in Elo divided by the constant σ, so
the best predictor is the same; only the starting point of training changes.

```
def predict(model, loader, mu, sd):
  model.eval()
  preds, targets, unseens = [], [], []
  for X_batch, lengths, y_batch, control, unseen in loader:
      z_pred = model(X_batch.to(device)).cpu() # pred in gpu then sent to cpu for numpy processing
      preds.append(z_pred * sd + mu)
      targets.append(y_batch)
      unseens.append(unseen)

  return (torch.cat(preds).squeeze(1).numpy(),
        torch.cat(targets).squeeze(1).numpy(),
        torch.cat(unseens).numpy())
```

----

**Optimization.** We minimize the L1 (mean absolute error) loss with Adam
(learning rate 10⁻³, batch size 256) for 30 epochs, and the training set is
shuffled every epoch. We train on L1 because it matches our evaluation metric
(MAE) and is less sensitive to outlier ratings than squared error. 

```
  optimizer = optim.AdamW(model.parameters(), lr, weight_decay=1e-2)
```

-----

### Validation

**Model selection.** After each epoch we compute the MAE on the full validation
set and keep a copy of the weights from the best epoch. When training ends, these
best weights are restored and the validation set is evaluated again with them, so
the reported validation numbers come from the selected model and not from the
last epoch. We select on the full validation set rather than on games where
neither player appears in training.

```
mae = np.abs(val_preds - val_targets).mean()
history.append((train_mae, mae))

if mae < best_mae:
    best_mae, best_epoch = mae, epoch + 1
    best_weights = copy.deepcopy(model.state_dict())
    bad_epochs = 0
```

-------

**Evaluation.** For each model we report two validation MAEs: one on all games,
and one on the subset of games where neither player appears in the training set.
The second number shows how the model does on new players, but it is noisy and covers mostly low-activity
players. The test set is not used during training or model selection; it is
evaluated once, at the end, and compared against the median-rating baseline
computed on the same target (average Elo) and the same games.

We train three models with this procedure: one on both time controls, one on
Classical only, and one on Blitz only. Each keeps its own μ and σ.

```
torch.manual_seed(42)
model_both, mu_both, sd_both, info_mlp_both = EloGuesser(create_model(), train_ds, train_dl, val_dl, name="MLP-Both")
torch.manual_seed(42)
model_classical, mu_c, sd_c, info_mlp_classical = EloGuesser(create_model(), train_ds_c, train_dl_c, val_dl_c, name="MLP-Classical")
torch.manual_seed(42)
model_blitz, mu_b, sd_b, info_mlp_blitz = EloGuesser(create_model(), train_ds_b, train_dl_b, val_dl_b, name="MLP-Blitz")

```

## Model architecture

-----

### MLP

**Model.** Each game is the sequence of its first 100 half-moves, with every move
(in SAN) mapped to an integer token. An embedding layer turns each token into a
32-dimensional vector, and the 100 vectors are flattened into a single
3,200-dimensional input. A multilayer perceptron (3200 → 160 → 80 → 40 → 10 → 1,
with ReLU activations) maps this input to one number: the predicted average Elo
of the two players.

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
        L4["Linear(40 → 10)<br/>+ ReLU"] --> L5["Linear(10 → 1)"] --> Out(["Output<br/>(Elo)"])
    end

    Stage1 --> Stage2 --> Stage3
```

-----

### CNN


**Model.**  Each move token is embedded into a 64-dimensional vector
(`padding_idx=0`, so padding maps to zeros). The sequence then passes through three `Conv1d` layers (128 filters, kernel size 5, padding 2, so the length stays 100), each followed by ReLU and dropout (p = 0.2).  After three layers, each output position sees 13 consecutive half-moves. Because games have different lengths, a mask zeroes every padded position after each layer; otherwise the convolution bias and windows that cross the end of the game would leak information about game length. The sequence is then summarized in two ways: 
1. a masked mean over the real moves only (the overall style of the game) 
2. a max over all positions (whether a pattern appears at least once). 

Padding cannot win the max because ReLU outputs are non-negative and padding is zero. The two 128-dimensional vectors are concatenated (256) and passed to a small head (256 → 64 → 1, ReLU, dropout) that outputs the standardized rating z. 

The output bias is initialized to 0, so training starts at the mean rating. The model has 501,697 parameters, fewer than the MLP's 668,701.

```mermaid
flowchart LR
    Input(["Input: Move IDs x<br/>(B, T)"])

    %% Mask & Embedding
    Input --> MaskGen["Binary Mask<br/>(x != 0).unsqueeze(1)<br/>(B, 1, T)"]
    Input --> Embed["Embedding + Transpose<br/>(B, 64, T)"]

    %% Conv Stack
    subgraph ConvBlock ["1D Conv Stack (3 Layers)"]
        direction LR
        Conv["Conv1d(in_ch, 128, k=5)<br/>(B, 128, T)"] --> ActMask["ReLU(h) * mask"] --> Drop["Dropout(0.2)"]
    end

    Embed --> Conv
    MaskGen -.->|"Zero padding<br/>every layer"| ActMask

    %% Pooling
    Drop --> MeanPool["Masked Mean Pool<br/>(B, 128)"]
    MaskGen -.->|"Valid length"| MeanPool
    Drop --> MaxPool["Global Max Pool<br/>(B, 128)"]

    %% Head
    MeanPool --> Concat["Concat [mean, max]<br/>(B, 256)"]
    MaxPool --> Concat

    subgraph MLPHead ["Prediction Head"]
        direction LR
        FC1["Linear(256, 64)<br/>+ ReLU + Dropout"] --> FC2["Linear(64, 1)<br/>(bias = 0)"]
    end

    Concat --> FC1
    FC2 --> Output(["Output: z-score<br/>(B, 1)"])
```

### Training and Validation MAE

Our MLP had issues with the validation MAE not following the training MAE, possible due to overfitting, so we hope to do more fiddling with the learning rate and structure in the future. 
<p align="center">
    <img width="30%" height="455" alt="image" src="https://github.com/user-attachments/assets/40326b10-d4ad-4497-b522-d99c2c6f3626" />
    <img width="30%" height="455" alt="image" src="https://github.com/user-attachments/assets/f7b946ef-9a72-43b5-b387-e43cec9b4543" />
    <img width="30%" height="455" alt="image" src="https://github.com/user-attachments/assets/c476c69a-d857-477b-9bf3-48ab03a83561" />
</p>

On the other hand, our CNN performed smoothly and looked much nicer doing so.
<p align="center">
    <img width="30%" height="455" alt="image" src="https://github.com/user-attachments/assets/23eb3cd3-afdc-4fab-9138-eee7013092ab" />
    <img width="30%" height="455" alt="image" src="https://github.com/user-attachments/assets/85263caf-236e-45ac-ab50-d9a5d2e7c175" />
    <img width="30%" height="455" alt="image" src="https://github.com/user-attachments/assets/aa3eba26-4a3c-47b3-adca-b67716100d5e" />
</p>    


## Results

### Baseline
As our baseline, we took the mean average error (MAE) gathered by comparing any input to the median Elo of our dataset (outputted to baseline_median.csv). In our case, this is preferable to mean squared error due to its interpretability with respect to actual Elo points; a residual of 100 $\text{Elo}^2$ is harder to comprehend than 10 Elo.

### Model performance

Here is our formatted results table.

| **model** | **setting** | **test MAE** | **baseline** | **test MAE (both unseen)** | **baseline (both unseen)** | **n unseen** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| MLP | Both | 157.5 | 188.2 | 166.5 | 200.1 | 279 |
| CNN | Both | 146.9 | 188.2 | 152.9 | 200.1 | 279 |
| MLP | Classical | 145.8 | 173.3 | 147.9 | 184.4 | 182 |
| CNN | Classical | 134.5 | 173.3 | 140.3 | 184.4 | 182 |
| MLP | Blitz | 171.1 | 201.8 | 201.7 | 225.3 | 97 |
| CNN | Blitz | 157.7 | 201.8 | 172.9 | 225.3 | 97 |


## Conclusion

Our CNN far outperformed our MLP when it came to predicting the Elo of the test set, leading by 10+ MAE on each group. Both datasets were much stronger with respect to Classical games than Blitz, which was a surprise to us, as we expected the chaos of Blitz to help show players' true colors. This is in part due to a lower baseline for Classical, meaning there is less spread in the data. An alternative hypothesis might assert that the Classical game is much more thought out, and thus not subject to the wiles of time-crunched gameplay. The biggest improvement from baseline to model was on CNN-Blitz (-44.1 MAE), while the weakest improvement was MLP-Classical (-27.5 MAE). All in all, our results were not as strong as we would have hoped, but there is definitely room for improvement, tweaking the models or possibly adding board state.

## Limitations

1. The instability of Elo (especially over small samples)
We recommend that this system be used for a larger set of games, as the game-to-game variance in appeared Elo score is strong enough to disrupt a lot of the signal that would be present. This can even be seen in Chess.com's estimated match ratings (where I (1000 Elo) have played poorly enough to get 200 Elo match ratings before). These differences just do not stabilize quickly enough for one game to be especially useful in estiamting actual Elo, but instead may provide some utility at showing how well a player did in a specific game.

2. Data leakage
The limited pool of players makes it impossible to avoid players appearing in both training/validation/test, so we combat this by testing MAE only on unseen players, as to prevent this bias from coming through. As such, our validation and testing pools are quite limited (a place for future development).

3. Dependence on opponent skill
The possible move sequences for a player are largely shaped by the inputs of the opponent, where a lower rated player's blunders may lead to obvious moves that wouldn't be needed at a high level. This can be solved by filtering the data by difference in Elo as to prevent gaps too wide from appearing in the data.

4. Our model does not take in move-by-move analysis
The results would be stronger if we inputted board state and centipawn analysis (as from Stockfish) alongside our move inputs, but this felt incorrect as it would involve using others' neural networks to supplant our information. The question we were hoping to answer involved taking a singular neural network to guess based on the moves alone.




## Social and ethical implications

Though there are no extremely obvious social/ethical implications to a model that guesses Elo, there are some smaller biases and possibilities that could have negative effects. The utility of this model is to run individual games through a model and see how well they grade out, allowing us to go from an over-the-board game to an online match rating. There is definitely the concerns of privacy, where though people may know that LiChess is open source, they may be uncomfortable with their chess data being used to feed a neural network. Additionally, with regards to the actual gameplay, a neural network that is trained on some games might punish players with more creative playstyles that are unseen to the model (the model may not like the incredible sacrifices of Mikhail Tal because it lacks the data to quantify this out-of-the-box thinking). Finally, there is a possibility that our neural network could be used to make accusations of cheating for a player whose scores far outclass their actual Elo. Though there is the positive aspect of upholding social expectations of fair play, there also lies the distinct possibility that any unreliability in this model could lead to false accusations of cheating, which we have seen have broader negative effects on the chess community (rest in peace Daniel Naroditsky).

## Future work

Some quicker things to fiddle with:
1. Tweak the learning rates and such in the MLP
2. Further development of our individual game predictor tool
3. Find new datasets to expand player base (better training)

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



