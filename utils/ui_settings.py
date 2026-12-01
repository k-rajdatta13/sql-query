import gradio as gr


class UISettings:
    @staticmethod
    def feedback(data: gr.LikeData):
        """Thumbs up/down on a chatbot answer (printed to the terminal)."""
        verdict = "upvoted" if data.liked else "downvoted"
        print(f"You {verdict} this response: {data.value}")
