from cnn import CNN
from arena import Arena
from players import PlayerNoSearch
from load_state import load_state
import matplotlib.pyplot as plt

player_one = CNN()
player_one = load_state("cnn_10x128_long_run.pt",player_one)
player_one = PlayerNoSearch(player_one,5)


player_two = load_state("cnn_10x128_long_run_50000.pt")
player_two = PlayerNoSearch(player_two,5)

black_wins = 0
white_wins = 0
player_one_wins = 0
player_two_wins = 0
for i in range(100):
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


