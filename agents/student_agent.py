"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from helpers import LINES                 # all the winning lines, used in the eval func this is for P2 so for the placeholder for eval func and ordering
from constants import *
import numpy as np
import time

from helpers import has_line  

#added variables we need
TIME_BUDGET = 1.8          # seconds we allow ourselves per move (the limit is 2.0 s, 0.2 s safety margin  i should ask TA id 1.8 is better than 1.5               
MAX_DEPTH = 20             # safety cap on iterative deepening
WIN_SCORE = 1000000      # score of a won position (plus the depth left, so faster wins score higher)
INF = float("inf")


class SearchTimeout(Exception):
    """raised inside alpha_beta when the time budget runs out."""


# =====================================================================  this is place hodler for person 2
LINE_WEIGHTS = (0, 1, 10, 100, 1000)   # value of a line holding 0..4 of one player's top pieces
# ^I like this might use this
#     if plyr_count: => if plyr_count != 0
#            score += LINE_WEIGHTS[plyr_count]
#        elif opp_count:
#            score -= LINE_WEIGHTS[opp_count]

def evaluate(board, reserves, player, opponent):
  # score_board
      owners, sizes = top_view(board)
      score = 0

      for line in LINES[WIN_LENGTH]:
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
    """
  def score_move(board, reserves, player, opponent, move, curr_score):
      # can move from other block? if look below block is opp_piece check if results their win
      trial_board, trial_reserves = copy_state(board, reserves)
      execute_move(trial_board, trial_reserves, player, move)
      
      owners, sizes = top_view(trial_board)
      new_score = self.score_board(trial_board, trial_reserves, player, opponent)

      if ((curr_score - new_score) >= self.thold):
        rem = max(1, int(np.sum(reserves)))
        return (new_score - (self.penalty * (MAX_PLIES/rem)))
      else:
        return new_score
        """


# attepmt 2 too sleepy to test rn will check in 8 hours bye
# ok back
def score_move(move, player, opponent, owners, sizes, board):
  
    # score in terms of move priority, not goodness
  
    score = 0
    dest_row, dest_col = move.dest
    piece_size = move.size
    dest_owner = owners[dest_row, dest_col]
    dest_size = sizes[dest_row, dest_col]

    # assuming we input the legal moves
    if dest_owner == opponent:
      score += 500
      if piece_size == MEDIUM: 
        score += 250
      elif piece_size == LARGE: 
        score += 100

    # dest line val & lifting from src line penalty
    for line in LINES[WIN_LENGTH]:
        if any(owners[row, col] == OBSTACLE for row, col in line):
          continue

        opp_large = False

        if (dest_row, dest_col) in line:
          plyr_count = 0
          opp_count = 0
          for r, c in line:
            if owners[r, c] == player:
              plyr_count += 1
            elif owners[r, c] == opponent:
              opp_count += 1
              if sizes[r, c] == LARGE:
                opp_large = True

          if not opp_large: 
            if plyr_count == 3:
              score += 5000
            elif plyr_count == 2:
              score += 500
            elif plyr_count == 1:
              score += 50

            if opp_count == 3:
              score += 4000
            elif opp_count == 2:
              score += 400
            elif opp_count == 1:
              score += 40
          else:
            if plyr_count == 3:
              score += 400
            elif plyr_count == 2:
              score += 40
            elif plyr_count == 1:
              score += 10

            if opp_count == 3:
              score += 5000
            elif opp_count == 2:
              score += 500
            elif opp_count == 1:
              score += 50

        # if moving from tile & not reserve, need line penalty
        # for every line that the source tile is part of
        if move.src is not None:
            row_src, col_src = move.src
            if (row_src, col_src) in line:
                lsrc_plyr_count = 0
                lsrc_opp_count = 0
                lsrc_opp_large = False
              
                for r, c in line:
                    if owners[r, c] == player:
                        lsrc_plyr_count += 1
                    elif owners[r, c] == opponent:
                        lsrc_opp_count += 1
                        if sizes[r, c] == LARGE:
                            lsrc_opp_large = True

                if lsrc_plyr_count >= 2:
                    score -= 250
                if lsrc_opp_count >= 2:
                    score -= 300
                  
    if move.src is not None:
        row_src, col_src = move.src
        lifted_owners = owners.copy()
        lifted_owners[row_src, col_src] = EMPTY
        for below_size in range(piece_size - 1, -1, -1):
            below_owner = board[row_src, col_src, below_size]
          
            if below_owner in (PLAYER_1, PLAYER_2):
                lifted_owners[row_src, col_src] = below_owner
                break

        if has_line(lifted_owners, opponent):
            score -= 100000
             

  # from reserve
    if move.src is None:
        score += 100
        if piece_size == SMALL:
            score += 50
        elif piece_size == MEDIUM:
            score += 25
    else:
        score -= 25

    return score

def order_moves(board, reserves, player, moves):
    if (len(moves) <= 1):
        return moves

    if player == 1:
      opponent = 2 
    else:
      opponent = 1
      
    owners, sizes = top_view(board)

    return sorted(moves, key=lambda m: score_move(m, player, opponent, owners, sizes, board), reverse=True)

'''
def order_moves(board, reserves, player, moves):
    """PLACEHOLDER move ordering (Person 2 replaces this).

    Return `moves` sorted best-first. Better ordering = more alpha-beta cutoffs = deeper search.
    """
    ms = get_valid_moves(board, reserves, player) 
    curr_score = score_board(board, reserves, player, opponent);
    #moves = sorted(ms, key=lambda m: self.score_move(board, reserves, player, opponent, m, curr_score), reverse=True)
    moves = sorted(ms, key=lambda m: evaluate(board, reserves, player, opponent), reverse=True)

    return moves
'''

# =====================================================================  lea - added the prentend moves for alpha beta 
def apply_move(board, reserves, player, move):
    #pretends to play a move on the board Because alpha-beta needs to pretend to play moves without actually changing the real game
    if move.src is None:                                  # placement from the reserve
        reserves[player, move.size] -= 1
    else:                                                 # board move: lift it from src
        board[move.src[0], move.src[1], move.size] = EMPTY
    board[move.dest[0], move.dest[1], move.size] = player


def undo_move(board, reserves, player, move):
    #undo the move we pretended to make cuz we want the og board state 
    board[move.dest[0], move.dest[1], move.size] = EMPTY
    if move.src is None:
        reserves[player, move.size] += 1
    else:
        board[move.src[0], move.src[1], move.size] = player


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()

        # attributes for the agent 
        self.name = "StudentAgent"
        self.me = 0
        self.opp = 0
        self.deadline = 0.0
        self.nodes = 0

        # stats from the last move for benchmarking
        self.last_depth = 0               # deepest search depth that fully finished
        self.last_nodes = 0               # positions visited
        self.last_score = 0               # score of the chosen move

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
    
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # replaced  the TODO iterative deepening alpha-beta, stopping well before 2 s.
        self.me = player
        self.opp = opponent
        self.deadline = start + TIME_BUDGET
        return self.iterative_deepening(board, reserves, start)

    # ================================================================= alpha beta (the actual dfs)
    def alpha_beta(self, board, reserves, depth, alpha, beta, maximizing):
        
        #2 sec move limit 
        self.nodes += 1
        if time.perf_counter()> self.deadline:
            raise SearchTimeout

        # this is base case
        if maximizing: # maximizing = true its MAAX's turn as Min just played 
            just_moved = self.opp
        else:
            just_moved = self.me
        winner = check_winner(board, just_moved)          # also handles the uncovering rule
        if winner == self.me:
            return WIN_SCORE + depth                      # we won +depth cuz its makes you win faster 
        if winner == self.opp:
            return -(WIN_SCORE + depth)                   # they won

        # if no one won have i reached my search limit 
        if depth == 0: #if yes estimate how good the positon is 
            return evaluate(board, reserves, self.me, self.opp)

        #  max node our turn, we pick the HIGHEST score
        if maximizing:
            best_value= -INF

            moves = get_valid_moves(board, reserves, self.me) # generate children
            if not moves:                                 # no legal move = we lose (referee rule)
                return -(WIN_SCORE + depth)

            ordered = order_moves(board, reserves, self.me, moves) # the ordering that person 2 need to implement

            #actual alpha beta algorithm
            for move in ordered:
                apply_move(board, reserves, self.me, move)    # play the move
                value = self.alpha_beta(board, reserves, depth - 1, alpha, beta, False)
                undo_move(board, reserves, self.me, move)     # put the board back

                if value > best_value:
                    best_value = value
                if best_value > alpha:
                    alpha = best_value

                if alpha >= beta:
                    break                                 # prune: the opponent will never allow this

            return best_value

        #  mins move, mirrors MAX but its MIN
        else:
            best_value = INF

            moves = get_valid_moves(board, reserves, self.opp) # generate children of node
            if not moves:                                 # no legal move = they lose (referee rule)
                return WIN_SCORE + depth

            ordered = order_moves(board, reserves, self.opp, moves)

            for move in ordered:
                apply_move(board, reserves, self.opp, move)   # play the move
                value = self.alpha_beta(board, reserves, depth - 1, alpha, beta, True)
                undo_move(board, reserves, self.opp, move)    # put the board back

                if value < best_value:
                    best_value = value
                if best_value < beta:
                    beta = best_value

                if alpha >= beta:
                    break                                 # prune: we will never allow this

            return best_value

    
    def alpha_beta_limited(self, board, reserves, moves, limit): # gives you best move and score so it applies alpha beta at each of its branches
   
  
        board, reserves = copy_state(board, reserves)   # if we time out midway, these half-changed copies are just thrown away
        alpha = -INF
        beta = INF
        best_move = moves[0]
        best_score = -INF

        for move in moves:
            apply_move(board, reserves, self.me, move)       # play our move
            # opponent replies next, with limit - 1 moves left to look ahead
            # (alpha_beta itself checks if this move already won or lost the game)
            score = self.alpha_beta(board, reserves, limit - 1, alpha, beta, False)
            undo_move(board, reserves, self.me, move)        # put the board back

            if score > best_score:
                best_move = move
                best_score = score
            if best_score > alpha:
                alpha = best_score

        return best_move, best_score


    def iterative_deepening(self, board, reserves, start):
        # get every legal move we can make rn (first layer of the tree)
        # except here we only need it once, for the root.
        moves = get_valid_moves(board, reserves, self.me)

        # if we somehow have no legal moves
        if not moves:                  
            # just return any move so step() doesnt crash this shoudl lowkey be dead code but its liek an extrea precaustion
            return random_move(board, reserves, self.me)


        best_move = moves[0]             
        best_score = -INF
        completed_limit = 0
        self.nodes = 0

        # everything in "try" can get cut off by SearchTimeout, alpha_beta raises it
        try:
     
            for limit in range(1, MAX_DEPTH + 1):

                ordered = order_moves(board, reserves, self.me, moves)

                # ordering so that the best move we searched at a previous depth comes first 
                new_order = []
                new_order.append(best_move)
                for m in ordered:
                    if m != best_move:
                        new_order.append(m)
                ordered = new_order

                #runnign the dfs(alpha beta pruning in this case) for iterative deepening 
                best_move, best_score = self.alpha_beta_limited(board, reserves, ordered, limit)

                completed_limit = limit   #only reached if this round finished in time

                if abs(best_score) >= WIN_SCORE:
                    break                 # found a forced win or loss going deeper won't change it

        # alpha_beta raised SearchTimeout cuz we ran out of time in the middle of a round
        except SearchTimeout:
            pass                          # keep the result of the last completed round

        # save stats about this move so we can benchmark them later
        # they dont change which move we play
        self.last_depth = completed_limit     # how deep we fully searched
        self.last_nodes = self.nodes          # how many positions we looked at
        self.last_score = best_score          # how good we think our chosen move is

        # return the best move from the deepest round that finished in time
        return best_move
    


        
  

