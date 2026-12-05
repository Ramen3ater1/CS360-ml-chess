# Processed data — Chess: Guess the Elo

Source: https://www.kaggle.com/datasets/arevel/chess-games (chess_games.csv)
Created: 2026-12-05 05:00 | Seed: 42

## Pipeline
1. Kept Lichess games whose Event is Classical, Blitz (tournaments included); dropped games with missing Elo,
   termination in ['Abandoned', 'Rules infraction'], or fewer than 10 half-moves.
2. Uniform random sample (bottom-k, seed 42): {'Classical': 100000, 'Blitz': 100000} games per control,
   out of {'Blitz': 2775540, 'Classical': 1642775} eligible (6,256,184 rows read).
3. Dropped 0 exact duplicates.
4. Split by White player (GroupShuffleSplit, 80%/10%/10%) on both controls together.
   39479 val/test games shared a player with train -> mode `flag`
   (drop = removed; flag = kept, use `unseen` mask for clean MAE).
5. Inputs = moves only (SAN, first 100 half-moves, vocab of 4375 from train).
   Excluded: WhiteElo/BlackElo (targets), RatingDiff, player names, Opening/ECO, Result, Termination, dates.

## Final counts
       Blitz  Classical
test    9909       9962
train  80115      79864
val     9976      10174

## Files
- `train/val/test.npz`: `X` (N x 100 int32 token ids, 0 = PAD), `lengths`, `y` (N x 2: white_elo, black_elo), `control` (0 Classical, 1 Blitz), `unseen` (N x 2, True = that player is not in train)
- `train/val/test.parquet`: same rows in the same order, with game_id and player names (for 2-game evaluation only, never model input)
- `vocab.json`, `meta.json`, `baseline_median.csv`

## Median baseline (MAE)
 train_on  median_elo  val_Classical_MAE  val_Blitz_MAE  test_Classical_MAE  test_Blitz_MAE
Classical      1700.0              185.9          220.7               190.1           217.7
    Blitz      1738.0              188.7          216.9               192.6           215.6
     Both      1718.0              186.6          218.4               190.7           216.2
