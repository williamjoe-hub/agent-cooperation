"""Independent longer self-play peers; paired evaluation is segregated from training."""
import peers28,ripen27,bench25,bench27
bench27.file=bench25.file=peers28.file
if __name__=='__main__':bench27.run(bench27.args())

