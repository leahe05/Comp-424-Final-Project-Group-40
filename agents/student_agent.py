"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.thold = 100000 #threshold
        self.penalty = 50000

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """

      
      # get ag_piece count per row/col/diag
      # 3 -> high win, must act (check rem block, empty? full? can place form reserve?
      # can move from other block? if look below block is opp_piece check if results their win
      # 2 -> nice, 3 -> eh

      moves = get_valid_moves(board, reserves, player) 
      curr_score = self.score_board(board, reserves, player, opponent);
      move_order = sorted(moves, key=lambda m: self.score_move(board, reserves, player, opponent, m, curr_score), reverse=True)



        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        return random_move(board, reserves, player)

    def score_board(self, board, reserves, player, opponent):
      owners, sizes = top_view(board)
      score = 0

      for line in LINES[4]:
        opp_count = 0
        plyr_count = 0
        opp_large = False
        plyr_large = False
        blocked = False
        for r, c in line:
          if owners[r, c] == OBSTACLE:
            blocked = True
            break
          
          if owners[r, c] == player:
            plyr_count += 1
            if sizes[r, c] == LARGE:
              plyr_large = True   
          elif owners[r, c] == opponent:
            opp_count += 1
            if sizes[r, c] == LARGE:
              opp_large = True

        if blocked:
          continue
          
        if ((plyr_count == 3) and (opp_large == False)): # high win
          score += 100000
        elif ((opp_count == 3) and (plyr_large == False)): # high risk
          score -= 100000
      
        if (opp_count == 2):
          score -= 1000
        if (plyr_count == 2): # cancel out if equal
          score += 1000
        
        if (opp_count == 1):
          score -= 100
        if (plyr_count == 1): # cancel out if equal
          score += 100
      
        if ((plyr_large == True) and (opp_large == False)):
          score += 10000
        elif ((opp_large == True) and (plyr_large == False)):
          score -= 10000

      plyr_large_res = int(reserves[player, LARGE])
      opp_large_res = int(reserves[opponent, LARGE])
      score += 25 * (plyr_large_res - opp_large_res)

      return score


        
    def score_move(self, board, reserves, player, opponent, move, curr_score):
      
      trial_board, trial_reserves = copy_state(board, reserves)
      execute_move(trial_board, trial_reserves, player, move)
      
      owners, sizes = top_view(trial_board)
      new_score = self.score_board(trial_board, trial_reserves, player, opponent)

      if ((curr_score - new_score) >= self.thold):
        rem = max(1, int(np.sum(reserves)))
        return (new_score - (self.penalty * (MAX_PLIES/rem))))
      else:
        return new_score

