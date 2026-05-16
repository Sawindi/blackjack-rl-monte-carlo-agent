import random
import numpy as np
from collections import defaultdict

from game_environment import BJGameEnvironment


# Action values used throughout the project
BJ_STICK_ACTION = 0
BJ_HIT_ACTION = 1
BJ_ALL_ACTIONS = [BJ_STICK_ACTION, BJ_HIT_ACTION]


def CreateInitialBJPolicy():
    """
    Creates the first simple policy before the agent learns.
    Stick on 20 or 21, otherwise hit.
    """
    bjDecisionPolicy = {}

    # Go through every possible Blackjack state used in this project
    for playerBJTotal in range(12, 22):
        for dealerVisibleBJCard in range(1, 11):
            for usableBJAceStatus in [True, False]:

                currentBJState = (
                    playerBJTotal,
                    dealerVisibleBJCard,
                    usableBJAceStatus
                )

                # Only stick when the hand is very strong
                if playerBJTotal >= 20:
                    bjDecisionPolicy[currentBJState] = BJ_STICK_ACTION
                else:
                    bjDecisionPolicy[currentBJState] = BJ_HIT_ACTION

    return bjDecisionPolicy


def SelectGreedyBJAction(stateActionValueTable, currentBJState):
    """
    Selects the action with the best learned Q-value.
    """
    stickActionValue = stateActionValueTable[currentBJState][BJ_STICK_ACTION]
    hitActionValue = stateActionValueTable[currentBJState][BJ_HIT_ACTION]

    # Choose the action that currently looks better
    if stickActionValue > hitActionValue:
        return BJ_STICK_ACTION
    elif hitActionValue > stickActionValue:
        return BJ_HIT_ACTION
    else:
        # If both are equal, choose randomly so there is no fixed bias
        return random.choice(BJ_ALL_ACTIONS)
    
def TrainBJMonteCarloExploringStarts(totalTrainingEpisodes):
    """
    Trains a blackjack policy using Monte Carlo Exploring Starts.
    """

    bjEnvironment = BJGameEnvironment()

    # Q-table: stores learned values for Stick and Hit for each state
    stateActionValueTable = defaultdict(lambda: np.zeros(2))

    # Counts visits so Q-values can be updated by averaging
    stateActionVisitCount = defaultdict(lambda: np.zeros(2))

    bjDecisionPolicy = CreateInitialBJPolicy()

    # Used later for the training convergence plot
    episodeRewardHistory = []

    for episodeNumber in range(totalTrainingEpisodes):
        # Start from a random valid Blackjack state
        currentBJState = bjEnvironment.StartExploringStartsBJGame()

        # First action is random in Exploring Starts
        selectedBJAction = random.choice(BJ_ALL_ACTIONS)

        # Stores the episode steps: state, action, reward
        bjEpisodeMemory = []

        isBJEpisodeFinished = False

        # Play one full episode
        while not isBJEpisodeFinished:
            nextBJState, bjEpisodeRewardValue, isBJEpisodeFinished = (
                bjEnvironment.ExecuteBJPlayerAction(selectedBJAction)
            )

            bjEpisodeMemory.append(
                (currentBJState, selectedBJAction, bjEpisodeRewardValue)
            )

            currentBJState = nextBJState

            # After the first random action, follow the current policy
            if not isBJEpisodeFinished:
                selectedBJAction = bjDecisionPolicy[currentBJState]

        finalEpisodeReturn = 0

        # First-visit MC: update only the first time each state-action appears
        visitedStateActionPairs = set()

        # Work backwards to calculate returns
        for currentBJState, selectedBJAction, bjEpisodeRewardValue in reversed(bjEpisodeMemory):
            finalEpisodeReturn += bjEpisodeRewardValue

            stateActionPair = (currentBJState, selectedBJAction)

            if stateActionPair not in visitedStateActionPairs:
                visitedStateActionPairs.add(stateActionPair)

                stateActionVisitCount[currentBJState][selectedBJAction] += 1

                visitCount = stateActionVisitCount[currentBJState][selectedBJAction]

                oldActionValue = stateActionValueTable[currentBJState][selectedBJAction]

                # Update Q-value using the average return from visits
                stateActionValueTable[currentBJState][selectedBJAction] = (
                    oldActionValue
                    + (finalEpisodeReturn - oldActionValue) / visitCount
                )

                # Improve the policy using the updated Q-values
                bjDecisionPolicy[currentBJState] = SelectGreedyBJAction(
                    stateActionValueTable,
                    currentBJState
                )

        episodeRewardHistory.append(finalEpisodeReturn)

    return bjDecisionPolicy, stateActionValueTable, episodeRewardHistory

def TrainBJOnPolicyFirstVisitMonteCarlo(
    totalTrainingEpisodes,
    explorationRate=0.1   # Tested using different values as, explorationRate = 0.05, 0.10, 0.30
):
    """
    Trains blackjack policy using On-Policy First-Visit Monte Carlo Control.
    """

    bjEnvironment = BJGameEnvironment()

    stateActionValueTable = defaultdict(lambda: np.zeros(2))
    stateActionVisitCount = defaultdict(lambda: np.zeros(2))

    bjDecisionPolicy = CreateInitialBJPolicy()

    episodeRewardHistory = []

    for episodeNumber in range(totalTrainingEpisodes):

        # On-policy method starts from a normal Blackjack game
        currentBJState = bjEnvironment.StartNewBJGame()

        bjEpisodeMemory = []

        isBJEpisodeFinished = False

        # Play one episode using epsilon-soft action selection
        while not isBJEpisodeFinished:

            # Sometimes explore randomly
            if random.random() < explorationRate:
                selectedBJAction = random.choice(BJ_ALL_ACTIONS)
            # Otherwise use the current learned policy
            else:
                selectedBJAction = bjDecisionPolicy[currentBJState]

            nextBJState, bjEpisodeRewardValue, isBJEpisodeFinished = (
                bjEnvironment.ExecuteBJPlayerAction(selectedBJAction)
            )

            bjEpisodeMemory.append(
                (currentBJState, selectedBJAction, bjEpisodeRewardValue)
            )

            currentBJState = nextBJState

        finalEpisodeReturn = 0

        visitedStateActionPairs = set()

        # Update values after the full episode finishes
        for currentBJState, selectedBJAction, bjEpisodeRewardValue in reversed(bjEpisodeMemory):

            finalEpisodeReturn += bjEpisodeRewardValue

            stateActionPair = (currentBJState, selectedBJAction)

            if stateActionPair not in visitedStateActionPairs:

                visitedStateActionPairs.add(stateActionPair)

                stateActionVisitCount[currentBJState][selectedBJAction] += 1

                visitCount = stateActionVisitCount[currentBJState][selectedBJAction]

                oldActionValue = stateActionValueTable[currentBJState][selectedBJAction]

                # Average return update for this state-action pair
                stateActionValueTable[currentBJState][selectedBJAction] = (
                    oldActionValue
                    + (finalEpisodeReturn - oldActionValue) / visitCount
                )

                # Store the best action found so far for this state
                greedyBJAction = SelectGreedyBJAction(
                    stateActionValueTable,
                    currentBJState
                )

                bjDecisionPolicy[currentBJState] = greedyBJAction

        episodeRewardHistory.append(finalEpisodeReturn)

    return bjDecisionPolicy, stateActionValueTable, episodeRewardHistory