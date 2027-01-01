from go_engine.network.cnn import CNN
from go_engine.players.arena import Arena
from go_engine.players.players import PlayerNoSearch
from go_engine.network.load_state import load_state
import matplotlib.pyplot as plt
from go_engine.players.monte_carlo_tree_search import PlayerWithSearch
from go_engine.paths import WEIGHTS_FOLDER
player_one = CNN()
player_one = load_state(WEIGHTS_FOLDER / "cnn_10x128_long_run.pt",player_one)
player_one = PlayerNoSearch(player_one,2)

player_two = CNN()
player_two = load_state(WEIGHTS_FOLDER / "cnn_10x128_long_run.pt")
player_two = PlayerWithSearch(model=player_two,amount_moves_playable=10000,amount_of_simulation=20,exploration_constant=1.0)

black_wins = 0
white_wins = 0
player_one_wins = 0
player_two_wins = 0
print("Starting Games")
for i in range(50):
    arena = Arena(player_one,player_two)
    if i%2==0:
        conditional = True
    else:
        conditional = False
    winner , history = arena.start_game(conditional)
    if winner == "Player 1":
        player_one_wins += 1
        if conditional == True:
            black_wins += 1
        else:
            white_wins +=1
    else:
        player_two_wins += 1
        if conditional == False:
            black_wins += 1
        else:
            white_wins += 1

    
    if i%50 == 0:
        print(winner)
plt.pie([player_one_wins,player_two_wins],labels=["Player 1", "Player 2"],autopct="%1.1f%%")
plt.title("Results")
plt.show()


plt.pie([black_wins,white_wins],labels=["Black","White"])
plt.show()


