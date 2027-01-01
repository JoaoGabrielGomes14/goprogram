from go_engine.custom_objects.game_in_sgf_structure import SGFGame
from go_engine.custom_objects.basic_position import BasicPosition
import numpy as np

PASS = 361
NO_MORE_MOVES = 362
NO_KO = 361


class PlayGame():
    def __init__(self,game_settings:SGFGame):
        self.winner = game_settings.winner
        self.komi = game_settings.komi
        self.handycap = game_settings.handycap
        self.moves = game_settings.moves
        self.start_game()

        if self.winner == 2: #the file has no result, play the game out and count it
            self.find_winner()
            self.start_game()


    def start_game(self):
        self.current_move_index = 0
        self.history = [361,361,361,361,361,361,361,361,361,361] #all no moves at the start
        self.board = np.zeros((19,19),dtype=np.int8)
        self.turn = -1 #black
        self.ko_point = NO_KO
        self.apply_handycap()


    @staticmethod
    def convert_move_into_grid_form(move):
        row = move // 19
        collumn = move % 19
        return row,collumn


    @staticmethod
    def neighbours(row,collumn):
        result = []
        if row < 18:
            result.append((row + 1,collumn))
        if row > 0:
            result.append((row - 1,collumn))
        if collumn < 18:
            result.append((row,collumn + 1))
        if collumn > 0:
            result.append((row,collumn - 1))
        return result


    def apply_handycap(self):
        for move in self.handycap:
            row,collumn = self.convert_move_into_grid_form(move)
            self.board[row][collumn] = -1
            self.turn = 1 #then white starts playing


    def give_position(self) -> BasicPosition:
        """the board right now, and the move that is played next"""
        if self.current_move_index < len(self.moves):
            next_play = self.moves[self.current_move_index]
        else:
            next_play = NO_MORE_MOVES

        return BasicPosition(
                board=self.board.copy(),
                history=np.array(self.history[-10:],dtype=np.uint16),
                next_play=np.uint16(next_play),
                winner=np.int8(self.winner),
                player=np.int8(self.turn),
                ko=np.uint16(self.ko_point),
                komi=np.float16(self.komi)
                )


    def play_move(self) -> BasicPosition:
        """play the next move of the game and give the position after it"""
        move = self.moves[self.current_move_index]
        self.ko_point = NO_KO #a ko only lasts one turn
        if move != PASS:
            row,collumn = self.convert_move_into_grid_form(move)
            self.board[row][collumn] = self.turn
            captured = self.remove_dead_enemies(row,collumn)
            if len(captured) == 1:
                self.find_ko_point(row,collumn,captured[0])

        self.history.append(move)
        self.turn = self.turn * -1
        self.current_move_index += 1
        return self.give_position()


    def remove_dead_enemies(self,row,collumn):
        """after a stone is placed at row,collumn, take off the enemy groups next to it with no liberties, and give back the stones taken"""
        enemy = self.turn * -1
        captured = []
        for neighbour_row,neighbour_collumn in self.neighbours(row,collumn):
            if self.board[neighbour_row][neighbour_collumn] == enemy:
                group = set()
                liberties = set()
                self.explore_group(neighbour_row,neighbour_collumn,group,liberties)
                if len(liberties) == 0:
                    for stone_row,stone_collumn in group:
                        self.board[stone_row][stone_collumn] = 0
                        captured.append((stone_row,stone_collumn))
        return captured


    def find_ko_point(self,row,collumn,captured_stone):
        """if the stone at row,collumn is alone and its only liberty is the stone it just captured, that point is the ko"""
        group = set()
        liberties = set()
        self.explore_group(row,collumn,group,liberties)
        if len(group) == 1 and len(liberties) == 1:
            captured_row,captured_collumn = captured_stone
            self.ko_point = captured_row * 19 + captured_collumn


    def explore_group(self,row,collumn,group,liberties):
        """recursively follow the group of the stone at row,collumn, saving its stones and its liberties"""
        color = self.board[row][collumn]
        group.add((row,collumn))
        for neighbour_row,neighbour_collumn in self.neighbours(row,collumn):
            if self.board[neighbour_row][neighbour_collumn] == color and (neighbour_row,neighbour_collumn) not in group:
                self.explore_group(neighbour_row,neighbour_collumn,group,liberties)
            elif self.board[neighbour_row][neighbour_collumn] == 0:
                liberties.add((neighbour_row,neighbour_collumn))


    def find_winner(self):
        """play the whole game, then count the area to know who won"""
        while self.current_move_index < len(self.moves):
            self.play_move()

        black_points,white_points = self.count_score()
        if black_points > white_points:
            self.winner = 0
        else:
            self.winner = 1


    def count_score(self):
        """chinese rules: stones on the board plus empty areas surrounded by only one color, komi for white"""
        black_points = 0.0
        white_points = float(self.komi)
        already_counted = set()

        for row in range(19):
            for collumn in range(19):
                if self.board[row][collumn] == -1:
                    black_points += 1
                elif self.board[row][collumn] == 1:
                    white_points += 1
                elif (row,collumn) not in already_counted:
                    region = set()
                    border_colors = set()
                    self.explore_empty_region(row,collumn,region,border_colors)
                    for point in region:
                        already_counted.add(point)
                    if border_colors == {-1}:
                        black_points += len(region)
                    elif border_colors == {1}:
                        white_points += len(region)

        return black_points,white_points


    def explore_empty_region(self,row,collumn,region,border_colors):
        """recursively follow connected empty points, saving which colors touch the region"""
        region.add((row,collumn))
        for neighbour_row,neighbour_collumn in self.neighbours(row,collumn):
            if self.board[neighbour_row][neighbour_collumn] == 0 and (neighbour_row,neighbour_collumn) not in region:
                self.explore_empty_region(neighbour_row,neighbour_collumn,region,border_colors)
            elif self.board[neighbour_row][neighbour_collumn] != 0:
                border_colors.add(int(self.board[neighbour_row][neighbour_collumn]))
