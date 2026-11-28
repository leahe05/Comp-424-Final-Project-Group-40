"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view,LINES)
from constants import *
import numpy as np
import time

@register_agent("roc_agent")          # do not change this string
class StudentAgent(Agent):

    search_time_limit = 1.8
    winning_score     = 1000000
    beam_width        = 10
    max_searchDepth   = 6     # this puts me within the limit of under 2 seconds


    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name       = "StudentAgent"
        self.deadline   = None
        self.call_count = 0

    #keep track of time
    def out_of_time(self):
        return (self.deadline - time.perf_counter()) <= 0.02

    #eval function is based on the number of lines, Lines(), lines that make me closer to a win
    #will be awarded more, however, a line that will make the opponent will be more prioritized
    #hence most min value to block it ASAP
    #based purely on the current view of the board

    def eval_function(self,board, reserves,player):

        opponent      = 3 - player
        owners, sizes = top_view(board)
        k             = WIN_LENGTH
        eval_value    = 0

        for line in LINES[k]:
            num_of_my_cells = num_of_opp_cells = 0
            obstacle        = False

            for r , c in line:
                owner_of_cell = int(owners[r,c])

                if(owner_of_cell==player):
                    num_of_my_cells +=1
                elif(owner_of_cell==opponent):
                    num_of_opp_cells +=1
                elif(owner_of_cell == OBSTACLE):
                    obstacle = True
                    break
            if obstacle:
                continue

            if num_of_opp_cells == 0 and num_of_my_cells>0:
                if num_of_my_cells   == k - 1: eval_value += 1000
                elif num_of_my_cells == k - 2: eval_value    += 30
                elif num_of_my_cells == k - 3: eval_value   += 3

            if num_of_my_cells == 0 and num_of_opp_cells > 0:
                if num_of_opp_cells   == k - 1: eval_value -=1200 #opponent should not be allowed the win
                elif num_of_opp_cells == k -2:  eval_value -=35
                elif num_of_opp_cells == k - 3: eval_value -=3

        return eval_value

    def alphabeta_minimax(self,board, reserves,player,depth,ply,alpha,beta):

        if self.out_of_time():
            return self.eval_function(board,reserves,player)

        #ply cap reached//no more moves //
        w = check_winner(board,3-player)

        if w == player:
            return self.winning_score + (1000-ply)
        if w != 0:
            return -self.winning_score-(1000-ply)

        if ply >= MAX_PLIES:
            return 0

        moves = get_valid_moves(board,reserves,player)

        if not moves:
            return -self.winning_score - (1000-ply)

        if depth == 0:
            return self.eval_function(board, reserves, player)

        if depth >=2:
            winning = []
            scored  = []

            for mv in moves:
                b,r = copy_state(board,reserves)
                execute_move(b,r,player,mv)
                if check_winner(b, player)==player:
                    winning.append(mv)

                else:
                    scored.append((self.eval_function(b,r,player),mv))
            scored.sort(key=lambda t: t[0], reverse=True)
            moves = winning + [mv for _ , mv in scored[:self.beam_width]]

        best = -float("inf")

        for mv in moves:
            b,r = copy_state(board,reserves)
            execute_move(b,r,player,mv)
            score = -self.alphabeta_minimax(b,r,3-player,depth-1,ply+1,-beta,-alpha)
            if score > best:
                best = score
            if score > alpha:
                alpha = score
            if alpha>=beta:
                break
            if self.out_of_time():
                break
        return best



    def step(self, board, reserves, player, opponent, look_ahead=4):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """

        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.

        self.deadline = time.perf_counter()+self.search_time_limit
        ply = 2 * self.call_count + player -1
        self.call_count +=1

        moves = get_valid_moves(board,reserves,player)

        if not moves:
            random_first_move = random_move(board,reserves,player)
            return random_first_move if random_first_move is not None else moves[0]
        if (len(moves)==1):
            return moves[0]

        #if I have a winning move, that is my priority
        for mv in moves:
            b,r = copy_state(board,reserves)
            execute_move(b,r,player,mv)
            if check_winner(b,player)==player:
                return mv

        #moves that will make the opponent win, I am dropping them ASAP before  evaluation

        safe,losing = [], []

        for mv in moves:
            b,r = copy_state(board,reserves)
            execute_move(b,r,player,mv)
            opponent_wins = False

            for om in get_valid_moves(b,r,opponent):
                b2,r2 = copy_state(b,r)
                execute_move(b2,r2,opponent,om)
                if check_winner(b2,opponent)==opponent:
                    opponent_wins = True
                    break
            (losing if opponent_wins else safe).append(mv)

        candidates = safe or losing or moves

        # sorting candidates based on my eval_function() now
        scored = []
        for mv in candidates:
            b,r = copy_state(board,reserves)
            execute_move(b,r,player,mv)
            scored.append((self.eval_function(b,r,player),mv))

        scored.sort(key=lambda t: t[0], reverse=True)
        ordered = [mv for _ , mv in scored]
        best_move= ordered[0]

        #I have my list sorted based on their eval values, now I will run IDS and get the
        # best possible move

        for depth in range (1,self.max_searchDepth+1):
            if self.out_of_time():
                break
            alpha = -float("inf")
            local_best,local_score = None , -float("inf")

            for mv in ordered:
                if self.out_of_time():
                    break
                b,r = copy_state(board,reserves)
                execute_move(b,r,player,mv)
                score = -self.alphabeta_minimax(b,r,opponent,depth-1,ply+1,-float("inf"),-alpha)
                if score > local_score:
                    local_score,local_best = score , mv
                    if score > alpha:
                        alpha = score
            if local_best is not None:
                best_move = local_best
            if local_score >= self.winning_score - 10000:
                break           ##forcing a win
            if self.out_of_time():
                break

        return best_move

