import torch
import pandas as pd
# import constants as cons
import matplotlib.pyplot as plt
from torch import nn
from torch_nn.player_ridge import (add_context_features, load_player_games, player_states, add_pregame_features,
                                   feature_columns)

TARGET_COL = 'xGD_per60_5v5'
WEIGHT_COL = 'toiSecs_5v5'
CONTEXT_GROUPS = {
    'opponent': ['opp_xGF_per60', 'opp_xGA_per60'],
    'team': ['team_xGF_per60', 'team_xGA_per60'],
    'home': ['is_home'],
    'relative': ['rel_xgd_per60'],
}
CONTEXT_COLS = [col for group in CONTEXT_GROUPS.values() for col in group]


class SequentialNNModel(nn.Module):
    '''
    A simple feedforward neural network with two hidden layers.
    The first hidden layer has 32 units, and the second has 16 units.
    Dropout with a probability of 0.2 is applied after each hidden layer.
    '''
    
    def __init__(self, input_dim):
        super().__init__()
        dropout_val = 0.2
        self.seq_layer = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout_val),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(dropout_val),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.seq_layer(x)


def main():

    # check PyTorch version
    print(f'PyTorch version: {torch.__version__}')

    # setup device agnostic code
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')

    # import player-game data
    print(f'loading player-game data...')
    player_games_df = load_player_games()
    states = player_states(player_games_df)
    feature_cols = feature_columns(states) + CONTEXT_COLS

    # add additional features
    print(f'adding pregame features...')
    rows = add_pregame_features(player_games_df, states)
    rows['is_defense'] = rows['positionGroup'].str.upper().str.startswith('D').astype(float)
    rows = add_context_features(rows, player_games_df)
    rows = rows[rows['hasShiftData'].astype(bool) & (rows[WEIGHT_COL] > 0)]
    rows = rows.sort_values(['gameDate', 'gameId'])

    # convert the input to tensors
    X_data = torch.tensor(rows[feature_cols].values, dtype=torch.float32)
    y_data = torch.tensor(rows[TARGET_COL].values, dtype=torch.float32).unsqueeze(1)
    weights = torch.tensor(rows[WEIGHT_COL].values, dtype=torch.float32).unsqueeze(1)

    # split by date, so one day's games are never in both sets
    cutoff = rows['gameDate'].iloc[int(0.8 * len(rows))]
    train_mask = torch.tensor((rows['gameDate'] < cutoff).values)
    X_train, y_train, w_train = X_data[train_mask], y_data[train_mask], weights[train_mask]
    X_test, y_test, w_test = X_data[~train_mask], y_data[~train_mask], weights[~train_mask]

    # put data on target device
    X_train, y_train, w_train = X_train.to(device), y_train.to(device), w_train.to(device)
    X_test, y_test, w_test = X_test.to(device), y_test.to(device), w_test.to(device)

    # plot the data
    # plot_predictions(X_train, y_train, X_test, y_test, feature_cols.index('long_xGF_5v5_per60'))
    test_rows = rows[rows['gameDate'] >= cutoff]
    baseline = test_rows['long_xGF_5v5_per60'] - test_rows['long_xGA_5v5_per60']
    plot_season(test_rows, baseline)

    # set the manual seed
    torch.manual_seed(42)

    # define a Sequential neural network model on the current device
    nn_model = SequentialNNModel(X_data.shape[1]).to(device)

    # standardize tensor data
    mean, std = X_train.mean(0), X_train.std(0).clamp(min=1e-8)
    X_train, X_test = (X_train - mean) / std, (X_test - mean) / std

    # setup loss function
    loss_fn = weighted_mse

    # setup optimizer
    # learning rate: also try 3e-4, 3e-3
    # weight decay: also try 1e-3, 1e-1
    optimizer = torch.optim.AdamW(nn_model.parameters(),
                                  lr=1e-3,
                                  weight_decay=1e-2)

    # train the model
    epochs = 30
    loss_list = []
    test_loss_list = []

    print(f"Starting training for {epochs} epochs...")
    for epoch in range(epochs):
        nn_model.train()

        epoch_loss = 0.0
        for idx in torch.randperm(len(X_train), device=device).split(1024):
            # 1. forward pass
            y_pred = nn_model(X_train[idx])

            # 2. Calculate the loss
            loss = loss_fn(y_pred, y_train[idx], w_train[idx])

            # 3. optimizer zero grad
            optimizer.zero_grad()

            # 4. perform backpropagation
            loss.backward()

            # 5. optimizer step
            optimizer.step()

            # accumulate the weighted loss for the epoch
            epoch_loss += loss.item() * w_train[idx].sum().item()

        # normalize the epoch loss by the total weight
        epoch_loss /= w_train.sum().item()

        # testing
        nn_model.eval()
        with torch.inference_mode():
            test_pred = nn_model(X_test)
            test_loss = loss_fn(test_pred, y_test, w_test)

        # print out the epoch results
        if epoch % 10 == 0: print(f'Epoch {epoch+1}/{epochs}, Train Loss: {loss.item():.4f}, Test Loss: {test_loss.item():.4f}')
        loss_list.append(epoch_loss)
        test_loss_list.append(test_loss.item())

    print(f'\nBaseline Weighted RMSE: {weighted_mse(torch.zeros_like(y_train), y_train, w_train).sqrt():.4f}')
    print('Ridge Weighted RMSE: 2.0433')
    print(f'Train Weighted RMSE: {torch.sqrt(torch.tensor(loss_list[-1])):.4f}')
    print(f'Test Weighted RMSE: {torch.sqrt(torch.tensor(test_loss_list[-1])):.4f}')

    # plot the training and test loss over epochs
    plot_loss(loss_list, test_loss_list, epochs)

    # # make predictions on the test set
    # nn_model.eval()
    # with torch.inference_mode():
    #     preds = nn_model(X_test.to(device)).cpu().squeeze(1).numpy()

    # # plot the predictions against the actual values for the test set
    # plot_season(test_rows, pd.Series(preds, index=test_rows.index))

    pass


def weighted_mse(preds, targets, weights):
    return (weights * (preds - targets) ** 2).sum() / weights.sum()


def plot_loss(loss_list, test_loss_list, epochs):
    # plot the training and test loss over epochs
    plt.figure(figsize=(10, 7))
    plt.plot(range(1, epochs + 1), loss_list, label="Train Loss")
    plt.plot(range(1, epochs + 1), test_loss_list, label="Test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Test Loss over Epochs")
    plt.legend()
    plt.show()


def plot_predictions(train_data, train_labels, test_data, test_labels, feature, predictions=None):
    """
    Plots training data, test data and compares predictions.
    """

    # initialize the figure for plotting
    plt.figure(figsize=(10, 7))

    # plot training data in blue
    plt.scatter(train_data[:, feature], train_labels, c="b", s=4, label="Training data")
    
    # plot test data in green
    plt.scatter(test_data[:, feature], test_labels, c="g", s=4, label="Testing data")

    if predictions is not None:
        # plot the predictions in red (predictions were made on the test data)
        plt.scatter(test_data[:, feature], predictions, c="r", s=4, label="Predictions")

    # show the legend
    plt.legend(prop={"size": 14})

    # open the chart
    plt.show()


def plot_season(rows, predictions, min_minutes=200):
    df = rows[['seasonName', 'playerId']].copy()
    df['toi'] = rows[WEIGHT_COL]
    df['actual'] = rows[TARGET_COL] * df['toi']
    df['pred'] = predictions.loc[rows.index] * df['toi']

    totals = df.groupby(['seasonName', 'playerId'])[['toi', 'actual', 'pred']].sum()
    totals = totals[totals['toi'] >= min_minutes * 60]
    actual = totals['actual'] / totals['toi']  # ice-time weighted averages
    pred = totals['pred'] / totals['toi']

    plt.figure(figsize=(8, 8))
    plt.scatter(pred, actual, s=12, alpha=0.5)
    plt.axline((0, 0), slope=1, color='black', linewidth=0.5)  # perfect prediction
    plt.xlabel('Predicted xGD/60')
    plt.ylabel('Actual xGD/60')
    plt.title(f'{len(totals)} player-seasons, r = {actual.corr(pred):.2f}')
    # plt.show()