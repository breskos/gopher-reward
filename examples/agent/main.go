// Command agent runs an agent in a simulated service: two offers, one context
// feature, rewards that arrive later by event ID, and a change in the rewards
// half way. It shows drift detection and guarded retraining.
package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/agent"
)

func main() {
	a, err := agent.New(agent.Config{
		Actions:   2,
		Dim:       1,
		Epsilon:   0.1,
		LogSize:   5000,
		MinEvents: 200,
		Seed:      1,
	})
	if err != nil {
		log.Fatal(err)
	}
	world := rand.New(rand.NewPCG(7, 8))
	ctx := context.Background()

	// Offer 0 pays 0.8 in the first half and offer 1 in the second half: the
	// change happens at event 1000.
	const events = 2000
	type pending struct {
		id     string
		action int
	}
	var queue []pending
	for i := range events {
		x := []float64{1}
		d, err := a.Act(x)
		if err != nil {
			log.Fatal(err)
		}
		queue = append(queue, pending{d.ID, d.Action})
		// Rewards arrive later, in the order of the decisions, with a delay of 20 events.
		if len(queue) > 20 {
			p := queue[0]
			queue = queue[1:]
			r := 0.2
			good := 0
			if i < events/2 {
				good = 0
			} else {
				good = 1
			}
			if p.action == good && world.Float64() < 0.8 {
				r = 1
			}
			if err := a.Reward(p.id, r); err != nil {
				log.Fatal(err)
			}
		}
		if (i+1)%250 == 0 {
			s, err := a.Retrain(ctx)
			switch {
			case errors.Is(err, agent.ErrNotEnough):
				// After a detected change only the events since it are used; the
				// retraining waits until there are enough of them.
				fmt.Printf("event %4d: waiting for enough events since the latest change\n", i+1)
			case err != nil:
				log.Fatal(err)
			default:
				fmt.Printf("event %4d: drift %-5v swapped %-5v version %d (live %.3f, candidate >= %.3f)\n",
					i+1, s.Drift, s.Swapped, s.Version, s.Live.Value, s.Candidate.Low)
			}
		}
	}
	fmt.Printf("final version %d, drift flag %v\n", a.Version(), a.Drifted())
}
