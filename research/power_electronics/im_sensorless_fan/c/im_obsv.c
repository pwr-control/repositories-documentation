/*
 * SPDX-License-Identifier: MIT
 * Rotor flux and speed of an induction motor with bemf_obsv of the library, unchanged.
 * Sketch of the note im_sensorless_fan.
 */
#include <im_obsv.h>

static float limit(float x, float max)
{
	return x > max ? max : (x < -max ? -max : x);
}

/* motor in per unit; gains of the observer: g, omega_n [rad/s], damping, f_speed [Hz] */
void im_obsv_init(volatile IM_OBSV *o, float ts, float omega_bez, float rs, float lsigma, float kr,
		float lm, float alpha, float g, float omega_n, float damping, float f_speed, float omega_lim)
{
	bemf_obsv_init(&o->obsv, g, 0.0f, g, 0.0f, omega_bez, 1.0f, rs, lsigma, 0.0f,
			omega_n*omega_n*ts, 2.0f*damping*omega_n*ts, 3.0f*omega_bez*ts, 0.0f, f_speed);
	bemf_obsv_ts(&o->obsv, ts);
	obsv_omega_flt_init(&o->obsv);
	o->kr = kr;
	o->lm = lm;
	o->alpha = alpha;
	o->omega_lim = omega_lim;
	im_obsv_start(o, 0.0f);
}

/* before every start; omega: speed from which the PLL begins [pu] */
void im_obsv_start(volatile IM_OBSV *o, float omega)
{
	bemf_obsv_reset(&o->obsv);
	o->obsv.omega_hat = omega;
	o->obsv.omega_hat_flt = omega;
	o->psi_i = 0.0f;
	o->slip = 0.0f;
}

/* every ts; u: voltage applied up to the sample of the currents i [pu] */
void im_obsv_process(volatile IM_OBSV *o, float u_alpha, float u_beta, float i_alpha, float i_beta)
{
	volatile BEMF_OBSV *f = &o->obsv;
	const float c = cosf(f->theta_hat);
	const float s = sinf(f->theta_hat);

	/* before the call: angle at this sample */
	o->theta = f->theta_hat;
	o->omega_s = f->omega_hat_flt;
	o->id = c*i_alpha + s*i_beta;
	o->iq = c*i_beta - s*i_alpha;

	/* in place of the flux of the magnets */
	f->motorc_psi_m_norm = o->kr*o->psi_i;
	bemf_obsv_process(f, u_alpha, u_beta, i_alpha, i_beta, 1.0f);
	f->omega_hat = limit(f->omega_hat, o->omega_lim);
	f->omega_hat_flt = limit(f->omega_hat_flt, o->omega_lim);

	/* current model (amplitude only), amplitude of the flux, slip, speed of the rotor */
	o->psi_i += f->ts*f->motorc_omega_bez*o->alpha*(o->lm*o->id - o->psi_i);
	o->psi = sqrtf(f->psi_r_alpha_hat*f->psi_r_alpha_hat + f->psi_r_beta_hat*f->psi_r_beta_hat)/o->kr;
	o->slip += f->omega_flt_g0*(o->alpha*o->lm*o->iq/fmaxf(o->psi, 0.1f) - o->slip);
	o->omega_r = o->omega_s - o->slip;
}
