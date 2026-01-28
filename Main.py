import torch
import Utils.TimeLogger as logger
from Utils.TimeLogger import log
from Params import args
from Model import Model, DenoisingNet
from DataHandler import DataHandler
import numpy as np
from Utils.Utils import calcRegLoss, pairPredict
import random

class Coach:
	def __init__(self, handler):
		self.handler = handler

		print('USER', args.user, 'ITEM', args.item)
		print('NUM OF INTERACTIONS', self.handler.trnLoader.dataset.__len__())
		self.metrics = dict()
		mets = ['Loss', 'preLoss', 'Recall', 'NDCG']
		for met in mets:
			self.metrics['Train' + met] = list()
			self.metrics['Test' + met] = list()

	def makePrint(self, name, ep, reses, save):
		ret = 'Epoch %d/%d, %s: ' % (ep, args.epoch, name)
		for metric in reses:
			val = reses[metric]
			ret += '%s = %.4f, ' % (metric, val)
			tem = name + metric
			if save and tem in self.metrics:
				self.metrics[tem].append(val)
		ret = ret[:-2] + '  '
		return ret

	def run(self):
		self.prepareModel()
		log('Model Prepared')

		recallMax = 0
		ndcgMax = 0
		bestEpoch = 0

		stloc = 0
		log('Model Initialized')

		for ep in range(stloc, args.epoch):
			temperature = max(0.05, args.init_temperature * pow(args.temperature_decay, ep))
			tstFlag = (ep % args.tstEpoch == 0)
			reses = self.trainEpoch(temperature)
			log(self.makePrint('Train', ep, reses, tstFlag))
			if tstFlag:
				reses = self.testEpoch()
				if (reses['Recall'] > recallMax):
					recallMax = reses['Recall']
					ndcgMax = reses['NDCG']
					bestEpoch = ep
				log(self.makePrint('Test', ep, reses, tstFlag))
			print()
		print('Best epoch : ', bestEpoch, ' , Recall : ', recallMax, ' , NDCG : ', ndcgMax)

	def prepareModel(self):
		self.model = Model().cuda()

		self.adj = self.handler.torchBiAdj.coalesce().cuda()

		self.generator = DenoisingNet(self.model.getGCN(), self.model.getEmbeds()).cuda()
		self.generator.set_fea_adj(args.user+args.item, self.adj)

		self.opt = torch.optim.Adam(self.model.parameters(), lr=args.lr, weight_decay=0)
		self.opt_gen = torch.optim.Adam(filter(lambda p: p.requires_grad, self.generator.parameters()), lr=args.lr, weight_decay=0, eps=args.eps)

	def trainEpoch(self, tem):
		trnLoader = self.handler.trnLoader
		trnLoader.dataset.negSampling()

		gen_loss_sum = 0.0
		bpr_loss_sum = cl_loss_sum = reg_loss_sum = ib_loss_sum = 0.0

		steps = len(trnLoader)

		for i, (ancs, poss, negs) in enumerate(trnLoader):

			self.opt.zero_grad()
			self.opt_gen.zero_grad()

			ancs = ancs.long().cuda()
			poss = poss.long().cuda()
			negs = negs.long().cuda()

			with torch.no_grad():
				adj1 = self.generator.generate(self.model.getEmbeds(), layer=0)
				adj2 = self.generator.generate(self.model.getEmbeds(), layer=1)

			z1 = self.model.gcn(adj1)
			z2 = self.model.gcn(adj2)
			z3 = self.model.gcn(self.adj)
			z4 = self.model.forward_graphcl_(self.generator)

			scl_loss = self.model.scl_loss(z1, z2, ancs, poss,0.2, 0.01, 0.4) * args.scl_reg1 + self.model.scl_loss(z3, z4, ancs, poss,0.2, 0.01, 0.4)*args.scl_reg2
			cl_loss_sum += float(scl_loss)

			scl_loss.backward()
			self.opt.step()
			self.opt.zero_grad()

			usrEmbeds, itmEmbeds = self.model.forward_gcn(self.adj)
			ancEmbeds = usrEmbeds[ancs]
			posEmbeds = itmEmbeds[poss]
			negEmbeds = itmEmbeds[negs]

			scoreDiff = pairPredict(ancEmbeds, posEmbeds, negEmbeds)
			bprLoss = -scoreDiff.sigmoid().log().mean()
			regLoss = calcRegLoss(self.model) * args.reg
			bpr_loss_sum += float(bprLoss)
			reg_loss_sum += float(regLoss)
			(bprLoss + regLoss).backward()

			gen_loss = self.generator(ancs, poss, negs, tem)
			gen_loss.backward()

			gen_loss_sum += float(gen_loss)

			self.opt.step()
			self.opt_gen.step()

			log(
				'Step %d/%d | gen %.3f | bpr %.3f | ssl %.3f | reg %.3f'
				% (
					i, steps,
					gen_loss_sum / (i + 1),
					bpr_loss_sum / (i + 1),
					cl_loss_sum / (i + 1),
					reg_loss_sum / (i + 1)
				),
				save=False, oneline=True
			)

		return {
			'Gen Loss': gen_loss_sum / steps,
			'BPR Loss': bpr_loss_sum / steps,
			'CL Loss': cl_loss_sum / steps,
			'Reg Loss': reg_loss_sum / steps,
		}

	def testEpoch(self):
		tstLoader = self.handler.tstLoader
		epRecall, epNdcg = [0] * 2
		i = 0
		num = tstLoader.dataset.__len__()
		steps = num // args.tstBat
		for usr, trnMask in tstLoader:
			i += 1
			usr = usr.long().cuda()
			trnMask = trnMask.cuda()
			usrEmbeds, itmEmbeds = self.model.forward_gcn(self.handler.torchBiAdj)
			allPreds = torch.mm(usrEmbeds[usr], torch.transpose(itmEmbeds, 1, 0)) * (1 - trnMask) - trnMask * 1e8
			_, topLocs = torch.topk(allPreds, args.topk)
			recall, ndcg = self.calcRes(topLocs.cpu().numpy(), self.handler.tstLoader.dataset.tstLocs, usr)
			epRecall += recall
			epNdcg += ndcg
			log('Steps %d/%d: recall = %.2f, ndcg = %.2f          ' % (i, steps, recall, ndcg), save=False, oneline=True)
		ret = dict()
		ret['Recall'] = epRecall / num
		ret['NDCG'] = epNdcg / num
		return ret

	def calcRes(self, topLocs, tstLocs, batIds):
		assert topLocs.shape[0] == len(batIds)
		allRecall = allNdcg = 0
		for i in range(len(batIds)):
			temTopLocs = list(topLocs[i])
			temTstLocs = tstLocs[batIds[i]]
			tstNum = len(temTstLocs)
			maxDcg = np.sum([np.reciprocal(np.log2(loc + 2)) for loc in range(min(tstNum, args.topk))])
			recall = dcg = 0
			for val in temTstLocs:
				if val in temTopLocs:
					recall += 1
					dcg += np.reciprocal(np.log2(temTopLocs.index(val) + 2))
			recall = recall / tstNum
			ndcg = dcg / maxDcg
			allRecall += recall
			allNdcg += ndcg
		return allRecall, allNdcg


def seed_it(seed):

	seed = args.seed
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)

	torch.backends.cudnn.benchmark = False
	torch.backends.cudnn.deterministic = True

if __name__ == '__main__':
	with torch.cuda.device(args.gpu):
		logger.saveDefault = True
		seed_it(args.seed)
		
		log('Start')
		handler = DataHandler()
		handler.LoadData()
		log('Load Data')

		coach = Coach(handler)
		coach.run()