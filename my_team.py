# claniol
# ---------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


# claniol
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

from collections import deque
from heapq import heappop, heappush

from contest.capture import MIN_FOOD, SIGHT_RANGE
from contest.capture_agents import CaptureAgent
from contest.game import Actions, Directions


#"infinite" distance (not reachable)
FAR = 10000
OFFENSE = "offense"
DEFENSE = "defense"


def create_team(first_index, second_index, is_red, **opts):
    #both agents share the same TeamPlan (maze tables, enemy beliefs, who defends)
    team = TeamPlan((first_index, second_index), is_red)
    agents = []
    for index in team.indices:
        agents.append(RouteAgent(index, team))
    return agents


#solves the chase game between a ghost and a pacman on one half of the maze
# they move one after the other. the pacman can stay, go back, or leave the half through any crossing
# (then it is safe). the ghost can never leave the half
# for every (ghost cell, pacman cell) and whose turn it is we store a "rank":
#  0 means the ghost can NOT force a catch (the pacman can always escape)
#  a number > 0 means the ghost can force a catch, and the smaller the number the faster
#  (rank 1 = they are already on the same square, the catch already happened)
#we compute it backwards from the catches (retrograde analysis), like the escape table in DeepClaniol
#but here we also get how many moves the catch takes
class Pursuit:
    def __init__(self, cells, steps, exits):
        n = len(cells)
        self.size = n

        #give the cells of this half their own numbers 0..n-1 ("local" numbers)
        self.local = {}
        for i in range(n):
            self.local[cells[i]] = i

        #moves[i] = local numbers of the cells you can go to from local cell i (staying included)
        moves = []
        for cell in cells:
            options = []
            for other in steps[cell]:
                options.append(self.local[other])
            moves.append(options)

        #number of options the pacman has from each cell. a crossing has one more option: leaving the
        #half, and that one is never a loss
        degree = []
        for i in range(n):
            options = len(moves[i])
            if cells[i] in exits:
                options += 1
            degree.append(options)

        #ghost_rank[ghost][pacman]: rank when the ghost moves next
        #pacman_rank[ghost][pacman]: rank when the pacman moves next
        self.ghost_rank = []
        self.pacman_rank = []
        #options_left[ghost][pacman]: pacman moves we dont know yet to be losing (when it gets to 0, every
        #move loses so the position is lost)
        options_left = []
        for ghost in range(n):
            self.ghost_rank.append([0] * n)
            self.pacman_rank.append([0] * n)
            options_left.append(list(degree))

        #start with the catches: ghost and pacman on the same square (rank 1)
        #the queue has the lost positions we still have to look backwards from
        queue = deque()
        for i in range(n):
            self.ghost_rank[i][i] = 1
            self.pacman_rank[i][i] = 1
            queue.append(("ghost moves", i, i))
            queue.append(("pacman moves", i, i))

        while queue:
            turn, ghost, pacman = queue.popleft()
            if turn == "ghost moves":
                #this position (ghost to move) is lost for the pacman. the positions before it are the ones
                #where the pacman moved here, from any cell next to this one
                rank = self.ghost_rank[ghost][pacman] + 1
                for previous in moves[pacman]:
                    #we already know that one
                    if self.pacman_rank[ghost][previous]:
                        continue
                    #one more pacman move from there loses
                    options_left[ghost][previous] -= 1
                    #if all of them lose, the pacman is lost there
                    if options_left[ghost][previous] == 0:
                        self.pacman_rank[ghost][previous] = rank
                        queue.append(("pacman moves", ghost, previous))
            else:
                # this position (pacman to move) is lost. the ghost just needs ONE move to get here, so every
                #position where the ghost was next to here (ghost to move) is lost too
                rank = self.pacman_rank[ghost][pacman] + 1
                for previous in moves[ghost]:
                    if not self.ghost_rank[previous][pacman]:
                        self.ghost_rank[previous][pacman] = rank
                        queue.append(("ghost moves", previous, pacman))

    #rank of the position with the hunter (ghost) and the runner (pacman) on these cells
    #hunter_moves = True if the ghost moves next, False if the pacman moves next
    def rank(self, hunter, runner, hunter_moves):
        if hunter_moves:
            table = self.ghost_rank
        else:
            table = self.pacman_rank
        return table[self.local[hunter]][self.local[runner]]


#everything about the maze that doesnt change during the game
class Maze:
    def __init__(self, walls, red, food):
        #all the free squares, column by column (x) and inside each column bottom to top (y)
        self.cells = []
        for x in range(walls.width):
            for y in range(walls.height):
                if not walls[x][y]:
                    self.cells.append((x, y))
        #ids[(x, y)] = number of that cell
        self.ids = {}
        for i in range(len(self.cells)):
            self.ids[self.cells[i]] = i

        #home[cell] = True if the cell is on our half (red has the columns x < width // 2)
        self.home = []
        for x, y in self.cells:
            self.home.append((x < walls.width // 2) == red)

        #halves[True] = cells of our half, halves[False] = cells of the enemy half
        self.halves = {True: [], False: []}
        for cell in range(len(self.cells)):
            self.halves[self.home[cell]].append(cell)

        #edges[cell] = the neighbouring cells (left, right, down, up) that are not walls
        self.edges = []
        for x, y in self.cells:
            neighbours = []
            for square in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if square in self.ids:
                    neighbours.append(self.ids[square])
            self.edges.append(tuple(neighbours))

        #steps[cell] = neighbours on the same half as the cell, plus the cell itself (staying)
        #this is how a ghost moves (it cant leave its half) and how we measure distances inside one half
        self.steps = []
        for cell in range(len(self.cells)):
            same_half = []
            for other in self.edges[cell]:
                if self.home[other] == self.home[cell]:
                    same_half.append(other)
            self.steps.append(tuple(same_half) + (cell,))

        #gates[side] = cells of that half that have a neighbour on the other half (the crossings)
        self.gates = {True: [], False: []}
        for side in (True, False):
            for cell in self.halves[side]:
                for other in self.edges[cell]:
                    if self.home[other] != side:
                        self.gates[side].append(cell)
                        break

        #gate_pair[gate] = the cell right on the other side of that crossing
        self.gate_pair = {}
        for side in (True, False):
            for gate in self.gates[side]:
                for other in self.edges[gate]:
                    if self.home[gate] != self.home[other]:
                        self.gate_pair[gate] = other
                        break

        #dist: distances without crossing the middle (inside one half), full_dist: normal distances
        self.dist = self.distances(self.steps)
        self.full_dist = self.distances(self.edges)

        #escape[cell] = moves to leave the half the cell is on (go to a crossing and step over)
        self.escape = []
        for cell in range(len(self.cells)):
            side = self.home[cell]
            options = []
            for gate in self.gates[side]:
                options.append(self.dist[cell][gate] + 1)
            if options:
                self.escape.append(min(options))
            else:
                self.escape.append(FAR)

        #one pursuit table for each half
        self.pursuit = {}
        for side in (True, False):
            self.pursuit[side] = Pursuit(self.halves[side], self.steps, set(self.gates[side]))

        #food_near[food cell] = other food cells within 4 steps (to prefer food that is in groups)
        food = self.encode(food)
        self.food_near = {}
        for cell in food:
            close = []
            for other in food:
                if other != cell and self.dist[cell][other] <= 4:
                    close.append(other)
            self.food_near[cell] = close

    #breadth first search from every cell. edges[cell] = cells you can go to from there
    def distances(self, edges):
        result = []
        for source in range(len(edges)):
            dist = [FAR] * len(edges)
            dist[source] = 0
            queue = deque([source])
            while queue:
                cell = queue.popleft()
                step = dist[cell] + 1
                for other in edges[cell]:
                    #first time we reach it is the shortest
                    if dist[other] == FAR:
                        dist[other] = step
                        queue.append(other)
            result.append(dist)
        return result

    #list of (x, y) -> set of cell numbers
    def encode(self, points):
        cells = set()
        for point in points:
            cells.add(self.ids[point])
        return cells


#what the 2 agents share: the maze, where we think the enemies are, who defends, where each one is going
class TeamPlan:
    def __init__(self, indices, red):
        self.indices = indices
        self.red = red
        self.maze = None
        #the agent that defends (the second one at the start)
        self.keeper = indices[1]
        # agent index -> cell it is going to (so the two raiders dont go for the same food)
        self.targets = {}

    #called once at the start of the game by the first agent
    def start(self, state, agent):
        walls = state.get_walls()
        food = agent.get_food(state).as_list()
        # build once per match and share the tables between the two agents
        self.maze = Maze(walls, self.red, food)
        self.enemies = agent.get_opponents(state)
        #belief[enemy] = {cell: probability}, at the start we know where they are
        self.belief = {}
        for enemy in self.enemies:
            start_cell = self.maze.ids[state.get_agent_position(enemy)]
            self.belief[enemy] = {start_cell: 1.0}
        self.clock = state.data.timeleft
        self.defended = self.maze.encode(agent.get_food_you_are_defending(state).as_list())
        self.defended_capsules = self.maze.encode(agent.get_capsules_you_are_defending(state))
        #food we have to bring home to win (all the food minus the MIN_FOOD that can stay), as an average
        #of both sides
        self.goal = (len(food) + len(self.defended)) / 2 - MIN_FOOD
        #time when the keeper last changed (FAR = never)
        self.roles_since = FAR
        #food our team had brought home at the last update
        self.last_bank = 0
        for index in self.indices:
            self.last_bank += state.get_agent_state(index).num_returned
        #moves since we last brought food home
        self.quiet = 0

    #update the beliefs about where the enemies are. positions = {agent index: cell} of the agents we see
    def update(self, state, agent, positions):
        maze = self.maze
        clock = state.data.timeleft

        #moves made since the last update (the engine counts timeleft down by 1 every move)
        if self.clock is not None and clock is not None:
            elapsed = max(0, self.clock - clock)
        else:
            elapsed = 2
        #who made those moves (agents move in order 0, 1, 2, 3, 0, ...)
        num_agents = state.get_num_agents()
        movers = []
        for moves_ago in range(elapsed, 0, -1):
            movers.append((agent.index - moves_ago) % num_agents)
        self.clock = clock

        #food or capsules we defend that disappeared since last time (someone ate them)
        defended = maze.encode(agent.get_food_you_are_defending(state).as_list())
        capsules = maze.encode(agent.get_capsules_you_are_defending(state))
        eaten = (self.defended - defended) | (self.defended_capsules - capsules)
        self.defended = defended
        self.defended_capsules = capsules

        #the agent that is moving now (the sonar distances are measured from it)
        observer = maze.cells[positions[agent.index]]
        #where our agents are (what we can see)
        eyes = []
        for index in self.indices:
            eyes.append(maze.cells[positions[index]])
        enemy_movers = []
        for mover in movers:
            if mover in self.enemies:
                enemy_movers.append(mover)

        for enemy in self.enemies:
            #we see it: we know exactly where it is
            if enemy in positions:
                self.belief[enemy] = {positions[enemy]: 1.0}
                continue

            invader = state.get_agent_state(enemy).is_pacman
            #it was the only enemy that moved and exactly one of our food/capsules disappeared: its there
            if invader and len(enemy_movers) == 1 and enemy_movers[0] == enemy and len(eaten) == 1:
                eaten_cell = list(eaten)[0]
                self.belief[enemy] = {eaten_cell: 1.0}
                continue

            #for each move it made, spread its probability over its neighbours and staying still
            prior = self.belief[enemy]
            for _ in range(enemy_movers.count(enemy)):
                expanded = {}
                for node, probability in prior.items():
                    options = maze.edges[node] + (node,)
                    share = probability / len(options)
                    for target in options:
                        expanded[target] = expanded.get(target, 0.0) + share
                prior = expanded

            #keep the cells that agree with what we see: on the right half (a pacman is on our half), not
            #close to our agents (we would see it), and possible with the noisy sonar distance
            reading = state.get_agent_distances()[enemy]
            valid = []
            for node in maze.halves[invader]:
                x, y = maze.cells[node]
                seen = False
                for eye_x, eye_y in eyes:
                    if abs(x - eye_x) + abs(y - eye_y) <= SIGHT_RANGE:
                        seen = True
                        break
                if seen:
                    continue
                distance = abs(x - observer[0]) + abs(y - observer[1])
                if state.get_distance_prob(distance, reading):
                    valid.append(node)

            total = 0
            for node in valid:
                total += prior.get(node, 0.0)
            if total:
                #normal case: keep the valid cells and make it sum to 1 again
                new_belief = {}
                for node in valid:
                    if node in prior:
                        new_belief[node] = prior[node] / total
                self.belief[enemy] = new_belief
            elif valid:
                #our map was wrong: every valid cell gets the same probability
                new_belief = {}
                for node in valid:
                    new_belief[node] = 1.0 / len(valid)
                self.belief[enemy] = new_belief
            else:
                # no idea where it is
                self.belief[enemy] = {}

        #count how long since we last brought food home
        banked = 0
        for index in self.indices:
            banked += state.get_agent_state(index).num_returned
        if banked != self.last_bank:
            self.quiet = 0
        else:
            self.quiet += elapsed
        self.last_bank = banked

    #decide if this agent attacks or defends this turn
    #turns = our moves left, lead = our score minus theirs
    def role(self, agent, state, positions, invaders, turns, lead):
        maze = self.maze
        player = agent.index
        mate = agent.mate
        me = state.get_agent_state(player)
        other = state.get_agent_state(mate)
        #if we are already a pacman we keep attacking
        if me.is_pacman:
            return OFFENSE
        if other.is_pacman:
            #the teammate is attacking so we defend
            self.keeper = player
        elif invaders and (self.roles_since == FAR or self.roles_since - (self.clock or 0) > 12):
            # hand off defense only when the other player has a clear head start
            #(and not more than once every 12 moves)
            #the invader carrying the most food
            target = max(invaders, key=lambda i: state.get_agent_state(i).num_carrying)
            if self.belief[target]:
                #its most likely cell
                node = max(self.belief[target], key=self.belief[target].get)
                current = self.keeper
                if current == player:
                    alternate = mate
                else:
                    alternate = player
                #swap if the other agent is more than 5 steps closer
                if maze.dist[positions[alternate]][node] + 5 < maze.dist[positions[current]][node]:
                    self.keeper = alternate
                    self.roles_since = self.clock or 0

        #winning at the end: everybody defends
        if lead > 0 and turns <= 50:
            return DEFENSE
        if invaders and player == self.keeper:
            return DEFENSE
        if player != self.keeper:
            return OFFENSE
        # a stalled raid gets a second angle while our half is clear
        #(nobody is invading, we are not winning and we havent banked food for a long time)
        if not invaders and lead <= 0 and self.quiet >= 145 and turns > 28:
            return OFFENSE
        return DEFENSE


class RouteAgent(CaptureAgent):
    def __init__(self, index, team):
        super().__init__(index)
        self.team = team
        #the index of the teammate
        for other in team.indices:
            if other != index:
                self.mate = other
                break
        #True while we are carrying food back home
        self.banking = False
        #our last 12 cells (to avoid going back and forth)
        self.recent = deque(maxlen=12)

    def register_initial_state(self, state):
        #we dont call CaptureAgent.register_initial_state bc we compute our own distances
        self.red = self.team.red
        self.register_team(self.get_team(state))
        if self.team.maze is None:
            self.team.start(state, self)

    def choose_action(self, state):
        team = self.team
        maze = team.maze
        #cell of every agent we can see
        positions = {}
        for i in range(state.get_num_agents()):
            position = state.get_agent_position(i)
            if position is not None:
                positions[i] = maze.ids[position]
        team.update(state, self, positions)
        pos = positions[self.index]
        x, y = maze.cells[pos]
        #moves[action] = cell we get to with that legal action
        moves = {}
        for action in state.get_legal_actions(self.index):
            dx, dy = Actions.direction_to_vector(action)
            moves[action] = maze.ids[x + dx, y + dy]
        me = state.get_agent_state(self.index)
        #enemies that are pacmans (on our half)
        invaders = []
        for enemy in team.enemies:
            if state.get_agent_state(enemy).is_pacman:
                invaders.append(enemy)
        clock = state.data.timeleft
        #our moves left (timeleft counts the moves of all 4 agents)
        if clock is not None:
            turns = (clock + 3) // 4
        else:
            turns = FAR
        lead = self.get_score(state)

        #if we are a normal ghost and we can eat an invader right now, do it
        if not me.is_pacman and not me.scared_timer:
            for action, node in moves.items():
                if maze.home[node]:
                    for invader in invaders:
                        if positions.get(invader) == node:
                            return action

        if team.role(self, state, positions, invaders, turns, lead) == DEFENSE:
            self.banking = False
            team.targets.pop(self.index, None)
            return self.defend(state, moves, pos, positions, invaders)
        self.recent.append(pos)
        return self.raid(state, moves, pos, positions, turns, lead)

    #no invader to chase: go to the crossing that best covers where the enemies could come in
    def patrol(self, pos, moves, positions):
        team = self.team
        maze = self.team.maze
        gates = maze.gates[True]
        if not gates:
            return Directions.STOP
        ally = positions[self.mate]
        #weight of each of our crossings: more if an enemy is probably close to the other side of it
        weights = []
        for gate in gates:
            enemy_gate = maze.gate_pair[gate]
            near = 0
            for belief in team.belief.values():
                for node, prob in belief.items():
                    near += prob / (2 + maze.dist[node][enemy_gate])
            weights.append(1 + 14 * near)

        #how badly we cover all the crossings if we stand on this cell (lower is better)
        #a crossing our teammate is close to counts as covered (+5 bc it is not really defending)
        def coverage(cell):
            total = 0
            for gate, weight in zip(gates, weights):
                total += weight * (min(maze.dist[cell][gate], maze.dist[ally][gate] + 5)
                                   + 0.25 * maze.dist[cell][gate])
            return total

        #best crossing to stand on (a bit closer is better), then the move that gets closer to it
        target = min(gates, key=lambda gate: coverage(gate) + 0.5 * maze.dist[pos][gate])
        return min(moves, key=lambda action: maze.dist[moves[action]][target])

    def defend(self, state, moves, pos, positions, invaders):
        team = self.team
        maze = self.team.maze
        #a defender never leaves our half
        home_moves = {}
        for action, cell in moves.items():
            if maze.home[cell]:
                home_moves[action] = cell
        #invaders we have some idea where they are
        tracked = []
        for invader in invaders:
            if team.belief[invader]:
                tracked.append(invader)
        if not tracked:
            return self.patrol(pos, home_moves, positions)

        scared = state.get_agent_state(self.index).scared_timer

        #which invader to go for (lower = more urgent): close ones, ones carrying food, and ones we can
        #surely catch (the pursuit table says so) first
        def priority(i):
            belief = team.belief[i]
            carrying = state.get_agent_state(i).num_carrying
            #expected distance to it
            distance = 0
            for node, p in belief.items():
                distance += p * maze.dist[pos][node]
            #we know exactly where it is and we are not scared
            if len(belief) == 1 and not scared:
                only_cell = list(belief.keys())[0]
                rank = maze.pursuit[True].rank(pos, only_cell, hunter_moves=True)
                if rank:
                    return min(distance, rank / 2) - 6 - min(5, carrying)
            return distance - min(8, 1.75 * carrying)

        enemy = min(tracked, key=priority)
        #its 16 most likely cells
        likely = sorted(team.belief[enemy].items(), key=lambda item: -item[1])[:16]
        carrying = state.get_agent_state(enemy).num_carrying
        #for each likely cell: where we should go. if it carries food we cut it off on its way home
        plans = []
        for node, p in likely:
            if carrying:
                plans.append((node, p, self.cutoff(pos, node)))
            else:
                plans.append((node, p, node))
        pursuit = maze.pursuit[True]

        #expected cost of a move over the likely cells of the invader (lower is better)
        def defense_cost(action):
            cell = home_moves[action]
            #small penalty for standing still
            if action == Directions.STOP:
                cost = 0.04
            else:
                cost = 0.0
            for node, probability, cutoff in plans:
                distance = maze.dist[cell][node]
                if scared:
                    #scared: go towards the cut off point but dont get within 3 of the invader
                    value = maze.dist[cell][cutoff] + 9 * max(0, 3 - distance)
                else:
                    #if after this move we can force a catch, that is great (and faster is better)
                    rank = pursuit.rank(cell, node, hunter_moves=False)
                    if rank:
                        value = 0.35 * rank - 30
                    else:
                        value = 0.7 * maze.dist[cell][cutoff] + 0.35 * distance
                cost += probability * value
            return cost

        return min(home_moves, key=defense_cost)

    #intercept a loaded invader on a short path to a reachable crossing
    #hunter = our cell, runner = the invader's cell. returns the cell we should go to
    def cutoff(self, hunter, runner):
        maze = self.team.maze
        run = maze.dist[runner]
        reach = maze.dist[hunter]
        #our crossings, the closest to the invader first
        gates = sorted(maze.gates[True], key=lambda gate: run[gate])
        if not gates or run[gates[0]] >= FAR:
            return runner
        goal = gates[0]
        #we cant get to its exit in time: just chase it
        if reach[goal] > run[goal] + 1:
            return runner
        route = maze.dist[goal]
        #cells on a shortest path from the invader to its exit that we reach before it (or right after)
        #take the one closest to the invader (meet it as early as possible)
        best = None
        for cell in maze.halves[True]:
            if run[cell] + route[cell] == run[goal] and reach[cell] <= run[cell] + 1:
                if best is None or (run[cell], reach[cell]) < (run[best], reach[best]):
                    best = cell
        if best is None:
            return goal
        return best

    #enemy ghosts we see (cell and scared time) and the crossings an invader is about to use
    def threats(self, state, positions):
        maze = self.team.maze
        ghosts = []
        crossings = set()
        for enemy in self.team.enemies:
            actor = state.get_agent_state(enemy)
            node = positions.get(enemy)
            if node is None:
                continue
            if not actor.is_pacman:
                ghosts.append((node, actor.scared_timer))
            elif node in maze.gate_pair and actor.scared_timer <= 1:
                #an invader on one of our crossings could step back and eat us there
                crossings.add(maze.gate_pair[node])
        return ghosts, crossings

    #shortest routes with a tactical first step and soft danger beyond it
    #returns costs[cell] = cost to get there and first[cell] = the first move of that route
    def routes(self, pos, moves, ghosts, crossings, capsules, carrying, direction):
        maze = self.team.maze
        #danger[cell]: extra cost for cells of the enemy half close to a ghost (that is not too scared)
        danger = [0.0] * len(maze.cells)
        for ghost, timer in ghosts:
            if timer > 12:
                continue
            distances = maze.dist[ghost]
            for cell in maze.halves[False]:
                #when the ghost can be there (and not scared anymore)
                eta = max(distances[cell], timer - 1)
                danger[cell] = max(danger[cell], 1.8 * max(0, 6 - eta))
        for cell in crossings:
            danger[cell] += 5

        costs = [float("inf")] * len(maze.cells)
        first = [None] * len(maze.cells)
        queue = []
        #the first step is checked more carefully than the rest of the route
        for action, cell in moves.items():
            #staying still is not a route
            if cell == pos:
                continue
            #small cost for turning around
            cost = 1.0
            if action == Directions.REVERSE[direction]:
                cost += 0.06
            #cost for going back to cells we were on recently (avoid going back and forth)
            cost += 0.8 * max(0, self.recent.count(cell) - 1)
            if not maze.home[cell] and cell not in capsules:
                cost += danger[cell]
                for ghost, timer in ghosts:
                    distance = maze.dist[ghost][cell]
                    #walking into the ghost or right next to it
                    if (distance == 0 and timer == 0) or (distance <= 1 and timer <= 1):
                        cost += 1000
                    elif timer <= 1 and distance <= 10:
                        #the pursuit table says the ghost can force a catch: the faster, the worse
                        #(and worse if we carry more food)
                        rank = maze.pursuit[False].rank(ghost, cell, hunter_moves=True)
                        if rank:
                            cost += max(0, 28 - rank) * (0.9 + 0.2 * min(5, carrying))
            costs[cell] = cost
            first[cell] = action
            heappush(queue, (cost, cell))

        #dijkstra from the first steps
        while queue:
            cost, cell = heappop(queue)
            #an old entry (we found a cheaper way to this cell later)
            if cost != costs[cell]:
                continue
            # a capsule changes the threat model. replan next turn after taking it
            if cell in capsules:
                continue
            for other in maze.edges[cell]:
                if other == pos:
                    continue
                if other in capsules:
                    route = cost + 1 + 0
                else:
                    route = cost + 1 + danger[other]
                if route < costs[other]:
                    costs[other] = route
                    first[other] = first[cell]
                    heappush(queue, (route, other))
        return costs, first

    #attack: eat food, go home when it is time (banking), avoid ghosts
    def raid(self, state, moves, pos, positions, turns, lead):
        team = self.team
        maze = self.team.maze
        me = state.get_agent_state(self.index)
        carrying = me.num_carrying
        food = maze.encode(self.get_food(state).as_list())
        capsules = maze.encode(self.get_capsules(state))
        ghosts, crossings = self.threats(state, positions)

        if maze.home[pos]:
            #back home, the food got banked
            self.banking = False
        else:
            exit_steps = maze.escape[pos]
            #how soon the closest ghost can reach us
            threat = FAR
            for ghost, timer in ghosts:
                threat = min(threat, max(maze.dist[ghost][pos], timer - 1))
            #how much food we carry before going home (more if home is far)
            limit = 5 + min(4, exit_steps // 4)
            #no ghost around and an enemy is attacking (so only one defends): we can carry more
            enemy_attacking = False
            for enemy in team.enemies:
                if state.get_agent_state(enemy).is_pacman:
                    enemy_attacking = True
            if threat >= 8 and enemy_attacking:
                limit += 4
            #reasons to go home with the food
            if carrying:
                go_home = (carrying >= limit
                           or (threat <= 5 and carrying >= 2)
                           or threat <= 2
                           or not food
                           or team.last_bank + carrying >= team.goal
                           or turns <= exit_steps + 8
                           or (lead > 0 and turns <= 50))
            else:
                go_home = False
            #once we start banking we keep banking until we are home. if we are winning at the very end
            #we also go home
            self.banking = self.banking or go_home or (lead > 0 and turns <= 40)
            if self.banking:
                #if one move takes us home take it
                for action, node in moves.items():
                    if maze.home[node]:
                        return action

        costs, first = self.routes(pos, moves, ghosts, crossings, capsules, carrying,
                                   me.configuration.direction)
        #where we want to go: home (crossings) and capsules when banking, otherwise food and capsules
        if self.banking or not (food or capsules):
            targets = set(maze.gates[True]) | capsules
        else:
            targets = food | capsules
        previous = team.targets.get(self.index)
        teammate_target = team.targets.get(self.mate)
        teammate_pos = positions[self.mate]
        #how long the enemy ghosts stay scared (the shortest one)
        power_timer = min((state.get_agent_state(i).scared_timer for i in team.enemies), default=0)

        #how good a target is (lower is better): the route cost plus some bonuses and penalties
        def value(node):
            cost = costs[node]
            if node in capsules:
                #a capsule is worth more if ghosts are around and they are not scared already
                if ghosts and power_timer <= 8:
                    return cost - 9
                return cost - 1.5
            if node not in food or self.banking:
                return cost
            distance = maze.full_dist[pos][node]
            #food with more food around it is better
            nearby = 0
            for other in maze.food_near.get(node, ()):
                if other in food:
                    nearby += 1
            cost -= min(nearby, 6) * 0.55
            #food far from our half is worse (more if we already carry food)
            if not carrying:
                cost += 0.1 * maze.escape[node]
            else:
                cost += 0.23 * maze.escape[node]
            #we would not make it home before the game ends
            if maze.escape[node] + distance >= turns:
                cost += 40
            #keep going for the same food as last turn
            if previous == node:
                cost -= 1.6
            #dont go for food right next to what the teammate is going for
            if teammate_target is not None and (not maze.home[teammate_pos] or teammate_target in food):
                cost += max(0, 5 - maze.dist[node][teammate_target])
            return cost

        #targets we can reach
        available = []
        for node in targets:
            if first[node] is not None:
                available.append(node)
        if not available:
            return Directions.STOP
        #best target (ties: the smallest cell number)
        target = min(available, key=lambda node: (value(node), node))
        team.targets[self.index] = target
        action = first[target]
        #dont cross into the enemy half if the only way is walking into a ghost
        if maze.home[pos] and not maze.home[moves[action]] and costs[target] >= 1000:
            return Directions.STOP
        return action
